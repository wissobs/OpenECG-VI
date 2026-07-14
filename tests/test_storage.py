import json

import numpy as np
import pandas as pd
import pytest

from src.storage.experiment_db import ExperimentDB
from src.storage.exporters import (export_dataframe_csv, export_json,
                                   export_signals_csv)
from src.utils.exceptions import ExportError


def test_export_csv_relisible(tmp_path, synthetic_ecg, fs):
    p = export_signals_csv(tmp_path / "signaux.csv", fs, synthetic_ecg,
                           filtered=synthetic_ecg * 0.9,
                           reconstructed=synthetic_ecg * 0.8)
    df = pd.read_csv(p)
    assert list(df.columns) == ["time_s", "original", "filtered", "reconstructed"]
    assert len(df) == len(synthetic_ecg)


def test_export_json_relisible(tmp_path):
    p = export_json(tmp_path / "res.json", {"cr": np.float64(4.2), "n": np.int64(7)})
    data = json.loads(p.read_text())
    assert data["cr"] == 4.2 and data["n"] == 7


def test_export_json_gere_nan_et_inf(tmp_path):
    """Le SNR peut valoir NaN : json.dumps echouerait sans conversion."""
    p = export_json(tmp_path / "r.json", {"snr": float("nan"), "x": float("inf")})
    assert json.loads(p.read_text()) == {"snr": None, "x": None}


def test_export_tableau(tmp_path):
    df = pd.DataFrame({"Methode": ["zlib"], "CR": [2.5]})
    assert pd.read_csv(export_dataframe_csv(tmp_path / "t.csv", df)).iloc[0]["CR"] == 2.5


def test_dossier_inaccessible(tmp_path):
    fichier = tmp_path / "bloquant"
    fichier.write_text("x")
    with pytest.raises(ExportError):
        export_json(fichier / "sous" / "r.json", {"a": 1})


def test_sauvegarde_et_rechargement_experience(tmp_path):
    db = ExperimentDB(tmp_path / "exp.db")
    exp_id = db.save(
        record_info={"record_name": "100", "channel": 0, "fs_hz": 360.0,
                     "n_samples": 3600, "duration_s": 10.0},
        preprocessing={"lowcut_hz": 0.5, "highcut_hz": 40.0},
        method="dwt",
        method_params={"wavelet": "db4", "level": 4},
        metrics={"cr": 8.1, "prd_percent": 1.9},
        files={"csv": "a.csv", "json": "a.json"},
    )
    charge = db.load(exp_id)
    assert charge["record_name"] == "100"
    assert charge["method"] == "dwt"
    assert charge["metrics"]["cr"] == 8.1
    assert charge["method_params"]["wavelet"] == "db4"
    assert len(db.list_experiments()) == 1


def test_experience_inexistante(tmp_path):
    assert ExperimentDB(tmp_path / "e.db").load("inexistant") is None
