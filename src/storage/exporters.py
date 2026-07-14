"""Export des signaux et des resultats en CSV et JSON."""

import json
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from src.utils.exceptions import ExportError
from src.utils.logging_setup import get_logger

logger = get_logger(__name__)


def _ensure_dir(path: Path) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ExportError(f"Dossier d'export inaccessible : {path.parent} ({exc})") from exc


def export_signals_csv(path: Path, fs: float, original: np.ndarray,
                       filtered: Optional[np.ndarray] = None,
                       reconstructed: Optional[np.ndarray] = None) -> Path:
    """Exporte les signaux alignes sur un axe temporel commun."""
    path = Path(path)
    _ensure_dir(path)
    n = len(original)
    data: Dict[str, Any] = {
        "time_s": np.arange(n) / float(fs),
        "original": np.asarray(original, dtype=np.float64),
    }
    if filtered is not None:
        data["filtered"] = np.asarray(filtered, dtype=np.float64)[:n]
    if reconstructed is not None:
        data["reconstructed"] = np.asarray(reconstructed, dtype=np.float64)[:n]
    try:
        pd.DataFrame(data).to_csv(path, index=False, float_format="%.6f")
    except OSError as exc:
        raise ExportError(f"Ecriture CSV impossible : {path} ({exc})") from exc
    logger.info("Signaux exportes -> %s", path)
    return path


def export_dataframe_csv(path: Path, df: pd.DataFrame) -> Path:
    path = Path(path)
    _ensure_dir(path)
    try:
        df.to_csv(path, index=False)
    except OSError as exc:
        raise ExportError(f"Ecriture CSV impossible : {path} ({exc})") from exc
    logger.info("Tableau exporte -> %s", path)
    return path


def _to_serializable(obj: Any) -> Any:
    """Rend les types NumPy serialisables en JSON."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return None if (np.isnan(v) or np.isinf(v)) else v
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, float):
        return None if (np.isnan(obj) or np.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {k: _to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_serializable(v) for v in obj]
    return obj


def export_json(path: Path, payload: Dict[str, Any]) -> Path:
    """Exporte les metadonnees, parametres et metriques."""
    path = Path(path)
    _ensure_dir(path)
    try:
        path.write_text(
            json.dumps(_to_serializable(payload), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    except OSError as exc:
        raise ExportError(f"Ecriture JSON impossible : {path} ({exc})") from exc
    logger.info("Resultats exportes -> %s", path)
    return path
