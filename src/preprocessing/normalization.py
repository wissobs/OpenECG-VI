"""Normalisation du signal.

Attention (decision technique importante du projet) :
la normalisation est faite POUR L'AFFICHAGE et l'analyse, jamais avant la
compression. Le PRD est un rapport d'energies : si on normalise avant de
compresser, on change l'echelle du signal et les PRD ne sont plus comparables
entre enregistrements. On compresse donc toujours le signal en unites
physiques (mV).
"""

import numpy as np

from src.utils.exceptions import EmptySignalError


def zscore(x: np.ndarray) -> np.ndarray:
    """Centre-reduit : moyenne 0, ecart-type 1."""
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        raise EmptySignalError("Normalisation impossible sur un signal vide.")
    std = x.std()
    if std == 0:
        return np.zeros_like(x)  # signal constant : rien a reduire
    return (x - x.mean()) / std


def minmax(x: np.ndarray) -> np.ndarray:
    """Ramene le signal dans [-1, 1]."""
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        raise EmptySignalError("Normalisation impossible sur un signal vide.")
    lo, hi = x.min(), x.max()
    if hi == lo:
        return np.zeros_like(x)
    return 2.0 * (x - lo) / (hi - lo) - 1.0


def normalize(x: np.ndarray, method: str = "zscore") -> np.ndarray:
    if method == "zscore":
        return zscore(x)
    if method == "minmax":
        return minmax(x)
    if method == "none":
        return np.asarray(x, dtype=np.float64).copy()
    raise ValueError(f"Methode de normalisation inconnue : '{method}'.")
