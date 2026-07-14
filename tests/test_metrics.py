import numpy as np
import pytest

from src.evaluation.metrics import (compression_ratio, compute_metrics, prd,
                                    reduction_percent, rmse, snr_db)
from src.utils.exceptions import EmptySignalError, MetricError


def test_rmse_nul_si_identique(synthetic_ecg):
    assert rmse(synthetic_ecg, synthetic_ecg) == 0.0


def test_prd_nul_si_identique(synthetic_ecg):
    assert prd(synthetic_ecg, synthetic_ecg) == 0.0


def test_rmse_valeur_analytique():
    """Erreur constante de 2 partout -> RMSE = 2."""
    x = np.zeros(100)
    y = np.full(100, 2.0)
    assert abs(rmse(x, y) - 2.0) < 1e-12


def test_prd_valeur_analytique():
    """Signal constant 1, reconstruction 0 -> erreur = signal -> PRD = 100 %."""
    x = np.ones(50)
    y = np.zeros(50)
    assert abs(prd(x, y) - 100.0) < 1e-9


def test_cr_valeur_analytique():
    assert compression_ratio(1000, 250) == 4.0


def test_reduction_valeur_analytique():
    assert abs(reduction_percent(1000, 250) - 75.0) < 1e-12


def test_cr_taille_nulle():
    with pytest.raises(MetricError):
        compression_ratio(1000, 0)


def test_prd_division_par_zero():
    """Signal d'energie nulle : le cahier des charges exige de gerer ce cas."""
    with pytest.raises(MetricError):
        prd(np.zeros(10), np.ones(10))


def test_longueurs_incompatibles():
    with pytest.raises(MetricError):
        rmse(np.ones(10), np.ones(9))


def test_signal_vide():
    with pytest.raises(EmptySignalError):
        rmse(np.array([]), np.array([]))


def test_snr_none_si_reconstruction_exacte(synthetic_ecg):
    """On ne renvoie pas 'infini' : on ne fabrique pas de valeur."""
    assert snr_db(synthetic_ecg, synthetic_ecg) is None


def test_compute_metrics_coherent(synthetic_ecg):
    m = compute_metrics("test", synthetic_ecg, synthetic_ecg,
                        original_bytes=1000, compressed_bytes=200,
                        compression_ms=1.0, decompression_ms=0.5, lossless=True)
    assert m.compression_ratio == 5.0
    assert m.exact_reconstruction is True
    assert m.rmse == 0.0 and m.prd_percent == 0.0
