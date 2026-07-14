import numpy as np

from src.analysis.adaptive import extract_features, recommend
from src.analysis.qrs_detection import compare_with_annotations, detect_qrs


def test_detection_qrs_trouve_les_battements(synthetic_ecg, fs):
    """L'ECG synthetique contient 72 bpm sur 10 s -> environ 12 battements."""
    res = detect_qrs(synthetic_ecg, fs)
    assert 10 <= res.r_peaks.size <= 14


def test_frequence_cardiaque_plausible(synthetic_ecg, fs):
    hr = detect_qrs(synthetic_ecg, fs).heart_rate_bpm
    assert hr is not None and 60 <= hr <= 85       # attendu ~72 bpm


def test_comparaison_annotations_parfaite():
    fs = 360.0
    ref = np.array([100, 460, 820, 1180])
    m = compare_with_annotations(ref, ref, fs)
    assert m["sensitivity"] == 1.0 and m["precision"] == 1.0 and m["f1_score"] == 1.0


def test_comparaison_annotations_avec_erreurs():
    fs = 360.0
    ref = np.array([100, 460, 820])
    det = np.array([102, 460, 3000])              # 2 bons, 1 faux, 1 manque
    m = compare_with_annotations(det, ref, fs)
    assert m["true_positives"] == 2
    assert m["false_positives"] == 1
    assert m["false_negatives"] == 1


def test_caracteristiques_extraites(synthetic_ecg):
    f = extract_features(synthetic_ecg)
    assert f.variance > 0 and f.mobility > 0


def test_recommandation_sans_perte_forcee(synthetic_ecg):
    r = recommend(synthetic_ecg, require_lossless=True)
    assert r["method"] in ("delta_zlib", "zlib")
    assert r["rationale"]                          # la decision est justifiee


def test_recommandation_signal_bruite(fs):
    """Signal tres bruite -> le systeme doit proposer la DWT."""
    rng = np.random.default_rng(0)
    t = np.arange(0, 10, 1 / fs)
    bruite = np.sin(2 * np.pi * 1.2 * t) + 0.8 * rng.standard_normal(t.size)
    r = recommend(bruite)
    assert r["method"] == "dwt"


def test_recommandation_toujours_justifiee(synthetic_ecg):
    r = recommend(synthetic_ecg)
    assert "features" in r and len(r["rationale"]) > 30
