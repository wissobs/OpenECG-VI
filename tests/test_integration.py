"""Tests d'integration : la chaine complete de bout en bout."""

import numpy as np
import pandas as pd

from src.acquisition.simulator import AcquisitionEngine, AcquisitionState
from src.evaluation.comparator import Comparator
from src.preprocessing.filters import FilterParameters
from src.preprocessing.pipeline import preprocess
from src.storage.experiment_db import ExperimentDB
from src.storage.exporters import export_dataframe_csv, export_json, export_signals_csv


def test_chaine_complete(synthetic_ecg, fs, tmp_path):
    """chargement -> pretraitement -> compression -> reconstruction -> metriques -> export."""
    # 1. Pretraitement
    pre = preprocess(synthetic_ecg, fs, FilterParameters())
    assert pre.filtered.size == synthetic_ecg.size

    # 2. Compression des 4 methodes sur EXACTEMENT le meme signal
    comp = Comparator(repeats=2)
    runs = comp.run(pre.filtered)
    assert set(runs) == {"delta", "delta_zlib", "zlib", "dwt"}

    # 3. Toutes reconstruisent a la bonne longueur
    for run in runs.values():
        assert run.reconstructed.size == pre.filtered.size

    # 4. zlib est exact BIT A BIT ; Delta est exact a l'arrondi machine pres
    #    (cumsum float64) ; la DWT est avec perte, par construction.
    assert runs["zlib"].metrics.exact_reconstruction
    assert runs["delta_zlib"].metrics.numerically_exact
    assert not runs["dwt"].metrics.numerically_exact

    # 5. Tableau comparatif
    df = comp.to_dataframe()
    assert len(df) == 4
    assert (df["Taille compressee (o)"] > 0).all()

    # 6. Conclusion prudente
    conclusion = comp.conclude()
    assert conclusion["meilleure_reduction"] in runs
    assert "Aucune methode n'est meilleure dans l'absolu" in conclusion["commentaire"]

    # 7. Export
    csv = export_signals_csv(tmp_path / "s.csv", fs, synthetic_ecg,
                             pre.filtered, runs["dwt"].reconstructed)
    table = export_dataframe_csv(tmp_path / "c.csv", df)
    js = export_json(tmp_path / "r.json", {"conclusion": conclusion})
    assert csv.exists() and table.exists() and js.exists()
    assert len(pd.read_csv(csv)) == synthetic_ecg.size

    # 8. Sauvegarde de l'experience
    db = ExperimentDB(tmp_path / "e.db")
    exp_id = db.save(
        record_info={"record_name": "synth", "channel": 0, "fs_hz": fs,
                     "n_samples": synthetic_ecg.size,
                     "duration_s": synthetic_ecg.size / fs},
        preprocessing=FilterParameters().as_dict(),
        method="dwt",
        method_params=runs["dwt"].payload_meta,
        metrics=runs["dwt"].metrics.as_dict(),
        files={"signals_csv": str(csv), "results_json": str(js)},
    )
    assert db.load(exp_id)["method"] == "dwt"


def test_comparaison_sur_donnees_identiques(synthetic_ecg, fs):
    """Exigence d'honnetete : meme entree pour toutes les methodes."""
    pre = preprocess(synthetic_ecg, fs, FilterParameters())
    comp = Comparator(repeats=1)
    runs = comp.run(pre.filtered)
    tailles = {r.metrics.original_bytes for r in runs.values()}
    assert len(tailles) == 1        # une seule taille originale = meme signal


def test_acquisition_simulee_complete(synthetic_ecg, fs):
    """Simulation jusqu'a la fin du signal."""
    e = AcquisitionEngine(synthetic_ecg, fs, buffer_seconds=3.0, speed_factor=10.0)
    e.start()
    recus = []
    for _ in range(2000):
        chunk = e.tick(30)
        if chunk.size:
            recus.append(chunk)
        if e.state is AcquisitionState.FINISHED:
            break
    total = np.concatenate(recus)
    assert total.size == synthetic_ecg.size
    np.testing.assert_allclose(total, synthetic_ecg)   # rien perdu, rien duplique


def test_delta_seul_versus_delta_zlib_sur_entiers(synthetic_ecg):
    """Demonstration chiffree pour la soutenance."""
    entiers = (synthetic_ecg * 200).astype(np.int16)
    comp = Comparator(repeats=1)
    runs = comp.run(entiers, methods=["delta", "delta_zlib", "zlib"])
    cr_delta = runs["delta"].metrics.compression_ratio
    cr_delta_zlib = runs["delta_zlib"].metrics.compression_ratio
    assert cr_delta < 1.05                      # Delta seul : aucun gain
    assert cr_delta_zlib > cr_delta * 1.5       # avec zlib : gain net
