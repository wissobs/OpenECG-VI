"""Sauvegarde des experiences en SQLite.

Chaque experience conserve : identifiant, horodatage, enregistrement, canal,
frequence d'echantillonnage, parametres de pretraitement, methode et parametres
de compression, metriques, et chemins des fichiers generes.

Un mecanisme simple permet de relister et de recharger une experience passee.
"""

import json
import sqlite3
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.utils.exceptions import ExportError
from src.utils.logging_setup import get_logger

logger = get_logger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS experiments (
    id                  TEXT PRIMARY KEY,
    created_at          TEXT NOT NULL,
    record_name         TEXT NOT NULL,
    channel             INTEGER NOT NULL,
    fs_hz               REAL NOT NULL,
    n_samples           INTEGER NOT NULL,
    duration_s          REAL NOT NULL,
    preprocessing_json  TEXT NOT NULL,
    method              TEXT NOT NULL,
    method_params_json  TEXT NOT NULL,
    metrics_json        TEXT NOT NULL,
    files_json          TEXT NOT NULL
);
"""


class ExperimentDB:
    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        try:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            with self._connect() as conn:
                conn.execute(_SCHEMA)
        except (OSError, sqlite3.Error) as exc:
            raise ExportError(f"Base d'experiences inaccessible : {self.db_path} ({exc})") from exc

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def save(self, record_info: Dict[str, Any], preprocessing: Dict[str, Any],
             method: str, method_params: Dict[str, Any],
             metrics: Dict[str, Any], files: Dict[str, str]) -> str:
        exp_id = uuid.uuid4().hex[:12]
        row = (
            exp_id,
            datetime.now().isoformat(timespec="seconds"),
            str(record_info["record_name"]),
            int(record_info["channel"]),
            float(record_info["fs_hz"]),
            int(record_info["n_samples"]),
            float(record_info["duration_s"]),
            json.dumps(preprocessing, ensure_ascii=False),
            str(method),
            json.dumps(method_params, ensure_ascii=False),
            json.dumps(metrics, ensure_ascii=False, default=str),
            json.dumps(files, ensure_ascii=False),
        )
        try:
            with self._connect() as conn:
                conn.execute(
                    "INSERT INTO experiments VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", row
                )
        except sqlite3.Error as exc:
            raise ExportError(f"Sauvegarde de l'experience impossible ({exc}).") from exc
        logger.info("Experience %s sauvegardee (%s / %s).", exp_id,
                    record_info["record_name"], method)
        return exp_id

    def list_experiments(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, created_at, record_name, channel, method "
                "FROM experiments ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]

    def load(self, experiment_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM experiments WHERE id = ?", (experiment_id,)
            ).fetchone()
        if row is None:
            return None
        d = dict(row)
        for key in ("preprocessing_json", "method_params_json", "metrics_json", "files_json"):
            d[key.replace("_json", "")] = json.loads(d.pop(key))
        return d
