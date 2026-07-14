"""Pipeline complet de pretraitement : filtrage puis normalisation optionnelle."""

from dataclasses import dataclass

import numpy as np

from src.preprocessing.filters import FilterParameters, bandpass_filter
from src.preprocessing.normalization import normalize


@dataclass
class PreprocessingResult:
    raw: np.ndarray            # signal d'origine
    filtered: np.ndarray       # apres passe-bande (unites physiques, mV)
    normalized: np.ndarray     # apres normalisation (affichage / analyse)
    params: FilterParameters


def preprocess(x: np.ndarray, fs: float, params: FilterParameters) -> PreprocessingResult:
    x = np.asarray(x, dtype=np.float64).ravel()
    filtered = bandpass_filter(x, fs, params)
    normalized = normalize(filtered, params.normalization)
    return PreprocessingResult(raw=x, filtered=filtered,
                               normalized=normalized, params=params)
