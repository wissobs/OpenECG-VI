"""Chargement de la configuration.

Aucun chemin local n'est code en dur : tous les chemins sont derives de la
racine du projet, calculee a partir de l'emplacement de ce fichier.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict

import json

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_CONFIG: Dict[str, Any] = {
    "data": {
        "raw_dir": "data/raw",
        "processed_dir": "data/processed",
        "exported_dir": "data/exported",
        "results_dir": "results",
        "default_record": "100",
        "default_channel": 0,
        # Segment de reference : 10 s a 360 Hz. Toutes les methodes de
        # compression sont comparees sur EXACTEMENT ce meme segment.
        "segment_seconds": 10.0,
    },
    "preprocessing": {
        "lowcut_hz": 0.5,
        "highcut_hz": 40.0,
        "order": 4,
        "normalization": "zscore",
    },
    "compression": {
        "wavelet": "db4",
        "level": 4,
        "threshold_mode": "soft",
        "threshold_strategy": "universal",
        "threshold_value": None,
        "quantize": False,
        "quantization_bits": 16,
    },
    "acquisition": {
        "buffer_seconds": 5.0,
        "speed_factor": 1.0,
        "timer_interval_ms": 30,
    },
    "database": {
        "sqlite_path": "data/exported/experiments.db",
    },
}


def _deep_update(base: dict, override: dict) -> dict:
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


@dataclass
class Config:
    """Vue objet de la configuration, avec resolution des chemins."""

    values: Dict[str, Any] = field(default_factory=lambda: json.loads(json.dumps(DEFAULT_CONFIG)))

    @classmethod
    def load(cls, path: Path | str | None = None) -> "Config":
        cfg = cls()
        if path is not None:
            p = Path(path)
            if p.exists():
                _deep_update(cfg.values, json.loads(p.read_text(encoding="utf-8")))
        return cfg

    def get(self, section: str, key: str) -> Any:
        return self.values[section][key]

    def path(self, section: str, key: str) -> Path:
        """Retourne un chemin absolu, cree le dossier parent si besoin."""
        p = PROJECT_ROOT / str(self.values[section][key])
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def dir(self, section: str, key: str) -> Path:
        p = PROJECT_ROOT / str(self.values[section][key])
        p.mkdir(parents=True, exist_ok=True)
        return p
