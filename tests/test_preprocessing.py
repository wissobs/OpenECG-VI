import numpy as np
import pytest

from src.preprocessing.filters import (FilterParameters, bandpass_filter,
                                       validate_filter)
from src.preprocessing.normalization import minmax, normalize, zscore
from src.preprocessing.pipeline import preprocess
from src.utils.exceptions import EmptySignalError, InvalidFilterParameterError


def test_longueur_preservee(synthetic_ecg, fs):
    out = bandpass_filter(synthetic_ecg, fs, FilterParameters())
    assert out.size == synthetic_ecg.size


def _amplitude_at(sig, freq, fs):
    spectrum = np.abs(np.fft.rfft(sig))
    freqs = np.fft.rfftfreq(sig.size, 1 / fs)
    return 2 * spectrum[np.argmin(np.abs(freqs - freq))] / sig.size


def test_derive_ligne_de_base_attenuee(fs):
    t = np.arange(0, 10, 1 / fs)
    x = 2.0 * np.sin(2 * np.pi * 0.15 * t) + np.sin(2 * np.pi * 5 * t)
    y = bandpass_filter(x, fs, FilterParameters())
    avant = _amplitude_at(x, 0.15, fs)
    apres = _amplitude_at(y, 0.15, fs)
    assert apres < avant / 10        # attenuation d'au moins un facteur 10


def test_bruit_haute_frequence_reduit(fs):
    t = np.arange(0, 10, 1 / fs)
    x = np.sin(2 * np.pi * 5 * t) + 0.5 * np.sin(2 * np.pi * 60 * t)
    y = bandpass_filter(x, fs, FilterParameters())
    assert _amplitude_at(y, 60, fs) < _amplitude_at(x, 60, fs) / 10


def test_bande_utile_preservee(fs):
    t = np.arange(0, 10, 1 / fs)
    x = np.sin(2 * np.pi * 5 * t)
    y = bandpass_filter(x, fs, FilterParameters())
    assert _amplitude_at(y, 5, fs) > 0.9 * _amplitude_at(x, 5, fs)


def test_coupure_au_dessus_de_nyquist_refusee(fs):
    with pytest.raises(InvalidFilterParameterError):
        validate_filter(fs, FilterParameters(highcut_hz=200.0), 4000)


def test_frequences_incoherentes_refusees(fs):
    with pytest.raises(InvalidFilterParameterError):
        validate_filter(fs, FilterParameters(lowcut_hz=40.0, highcut_hz=0.5), 4000)


def test_signal_trop_court_refuse(fs):
    with pytest.raises(EmptySignalError):
        validate_filter(fs, FilterParameters(), n_samples=5)


def test_zscore():
    x = np.array([1.0, 2.0, 3.0, 4.0])
    z = zscore(x)
    assert abs(z.mean()) < 1e-12
    assert abs(z.std() - 1.0) < 1e-12


def test_zscore_signal_constant():
    """Signal constant : ecart-type nul, pas de division par zero."""
    np.testing.assert_allclose(zscore(np.full(10, 3.0)), np.zeros(10))


def test_minmax_borne():
    y = minmax(np.array([-5.0, 0.0, 5.0]))
    assert y.min() >= -1.0 and y.max() <= 1.0


def test_pipeline_complet(synthetic_ecg, fs):
    res = preprocess(synthetic_ecg, fs, FilterParameters())
    assert res.raw.size == res.filtered.size == res.normalized.size
