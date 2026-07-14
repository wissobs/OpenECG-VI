"""Generateur d'ECG synthetique.

Utilise UNIQUEMENT lorsque la base MIT-BIH n'est pas accessible (pas de reseau,
machine hors ligne). Tout resultat produit a partir de ce generateur est
explicitement etiquete "SYNTHETIQUE" : il ne doit jamais etre presente comme
un resultat obtenu sur des donnees reelles.

Modele : chaque battement est une somme de gaussiennes (P, Q, R, S, T), auquel
on ajoute une derive respiratoire et un bruit de mesure.
"""

import numpy as np


def generate_ecg(duration_s: float = 10.0, fs: float = 360.0, bpm: float = 72.0,
                 noise_sigma: float = 0.02, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)      # graine fixe : resultats reproductibles
    t = np.arange(0, duration_s, 1.0 / fs)
    signal = np.zeros_like(t)

    for beat in np.arange(0.4, duration_s, 60.0 / bpm):
        signal += 0.10 * np.exp(-((t - (beat - 0.20)) ** 2) / (2 * 0.025 ** 2))   # P
        signal -= 0.15 * np.exp(-((t - (beat - 0.02)) ** 2) / (2 * 0.007 ** 2))   # Q
        signal += 1.00 * np.exp(-((t - beat) ** 2) / (2 * 0.010 ** 2))            # R
        signal -= 0.20 * np.exp(-((t - (beat + 0.02)) ** 2) / (2 * 0.007 ** 2))   # S
        signal += 0.25 * np.exp(-((t - (beat + 0.30)) ** 2) / (2 * 0.040 ** 2))   # T

    signal += 0.25 * np.sin(2 * np.pi * 0.20 * t)          # derive respiratoire
    signal += noise_sigma * rng.standard_normal(t.size)     # bruit de mesure
    return signal
