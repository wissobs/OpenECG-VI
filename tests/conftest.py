"""Fixtures partagees.

Les tests n'exigent PAS de connexion Internet : un ECG synthetique realiste
sert de reference. Les tests qui ont besoin de vraies donnees MIT-BIH sont
marques et sautes si l'enregistrement n'est pas dans le cache local.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture
def fs() -> float:
    return 360.0


@pytest.fixture
def synthetic_ecg(fs) -> np.ndarray:
    """ECG synthetique : 10 s, 72 bpm, avec derive de ligne de base et bruit."""
    rng = np.random.default_rng(42)          # graine fixe = resultats reproductibles
    duration = 10.0
    t = np.arange(0, duration, 1.0 / fs)
    signal = np.zeros_like(t)

    for beat in np.arange(0.4, duration, 60.0 / 72.0):   # 72 bpm
        signal += 0.10 * np.exp(-((t - (beat - 0.20)) ** 2) / (2 * 0.025 ** 2))  # onde P
        signal += 1.00 * np.exp(-((t - beat) ** 2) / (2 * 0.010 ** 2))           # R
        signal -= 0.15 * np.exp(-((t - (beat - 0.02)) ** 2) / (2 * 0.007 ** 2))  # Q
        signal -= 0.20 * np.exp(-((t - (beat + 0.02)) ** 2) / (2 * 0.007 ** 2))  # S
        signal += 0.25 * np.exp(-((t - (beat + 0.30)) ** 2) / (2 * 0.040 ** 2))  # onde T

    signal += 0.25 * np.sin(2 * np.pi * 0.20 * t)        # derive respiratoire
    signal += 0.02 * rng.standard_normal(t.size)          # bruit de mesure
    return signal
