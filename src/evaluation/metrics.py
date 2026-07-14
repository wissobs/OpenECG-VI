"""Metriques d'evaluation de la compression.

    CR   = taille originale / taille compressee            (sans unite, > 1 = gain)
    RMSE = sqrt( (1/N) * somme( (x_i - x_hat_i)^2 ) )      (en mV, comme le signal)
    PRD  = sqrt( somme((x_i-x_hat_i)^2) / somme(x_i^2) ) * 100   (en %)

Difference entre RMSE et PRD (question de soutenance) :
le RMSE est une erreur ABSOLUE : il s'exprime dans l'unite du signal, donc sa
valeur depend de l'amplitude de l'ECG. Le PRD est une erreur RELATIVE : c'est
le rapport entre l'energie de l'erreur et l'energie du signal. On peut donc
comparer le PRD entre deux enregistrements d'amplitudes differentes, ce que le
RMSE ne permet pas. En compression ECG, le PRD est la metrique de reference.

Reperes de qualite couramment cites dans la litterature ECG :
    PRD < 2 %   : tres bonne qualite
    2 - 9 %     : qualite bonne a acceptable
    > 9 %       : degradation potentiellement visible
Ces seuils sont indicatifs et n'ont AUCUNE valeur de certification medicale.
"""

from dataclasses import asdict, dataclass
from typing import Dict, Optional

import numpy as np

from src.utils.exceptions import EmptySignalError, MetricError


@dataclass
class Metrics:
    method: str
    original_bytes: int
    compressed_bytes: int
    compression_ratio: float
    reduction_percent: float
    rmse: float
    prd_percent: float
    snr_db: Optional[float]
    compression_ms: float
    decompression_ms: float
    lossless: bool
    exact_reconstruction: bool          # egalite BIT A BIT (np.array_equal)
    numerically_exact: bool             # egal a l'arrondi machine pres

    def as_dict(self) -> Dict:
        return asdict(self)


def _check(original: np.ndarray, reconstructed: np.ndarray):
    x = np.asarray(original, dtype=np.float64).ravel()
    y = np.asarray(reconstructed, dtype=np.float64).ravel()
    if x.size == 0:
        raise EmptySignalError("Calcul de metrique impossible sur un signal vide.")
    if x.size != y.size:
        raise MetricError(
            f"Longueurs incompatibles : original {x.size}, reconstruit {y.size}."
        )
    return x, y


def rmse(original: np.ndarray, reconstructed: np.ndarray) -> float:
    x, y = _check(original, reconstructed)
    return float(np.sqrt(np.mean((x - y) ** 2)))


def prd(original: np.ndarray, reconstructed: np.ndarray) -> float:
    """PRD en pourcentage. Leve une erreur si le signal est d'energie nulle."""
    x, y = _check(original, reconstructed)
    energy = float(np.sum(x ** 2))
    if energy == 0.0:
        # Division par zero : cas explicitement liste dans le cahier des charges.
        raise MetricError(
            "PRD indefini : le signal original a une energie nulle (signal constant a zero)."
        )
    return float(np.sqrt(np.sum((x - y) ** 2) / energy) * 100.0)


def snr_db(original: np.ndarray, reconstructed: np.ndarray) -> Optional[float]:
    x, y = _check(original, reconstructed)
    noise = float(np.sum((x - y) ** 2))
    signal_energy = float(np.sum(x ** 2))
    if signal_energy == 0.0:
        return None
    if noise == 0.0:
        return None   # reconstruction exacte : SNR infini, on ne l'invente pas
    return float(10.0 * np.log10(signal_energy / noise))


def compression_ratio(original_bytes: int, compressed_bytes: int) -> float:
    if compressed_bytes <= 0:
        raise MetricError("Taille compressee nulle ou negative : CR indefini.")
    return float(original_bytes) / float(compressed_bytes)


def reduction_percent(original_bytes: int, compressed_bytes: int) -> float:
    if original_bytes <= 0:
        raise MetricError("Taille originale nulle : reduction indefinie.")
    return (1.0 - compressed_bytes / original_bytes) * 100.0


def compute_metrics(method: str, original: np.ndarray, reconstructed: np.ndarray,
                    original_bytes: int, compressed_bytes: int,
                    compression_ms: float, decompression_ms: float,
                    lossless: bool) -> Metrics:
    x, y = _check(original, reconstructed)
    exact = bool(np.array_equal(x, y))
    # Une methode "sans perte" sur float64 peut ne pas etre exacte bit a bit a
    # cause de l'arrondi de la somme cumulee (cas de Delta). On distingue donc
    # les deux notions au lieu de les confondre.
    numerically_exact = bool(np.allclose(x, y, rtol=0.0, atol=1e-12))
    return Metrics(
        method=method,
        original_bytes=int(original_bytes),
        compressed_bytes=int(compressed_bytes),
        compression_ratio=compression_ratio(original_bytes, compressed_bytes),
        reduction_percent=reduction_percent(original_bytes, compressed_bytes),
        rmse=rmse(x, y),
        prd_percent=prd(x, y),
        snr_db=snr_db(x, y),
        compression_ms=float(compression_ms),
        decompression_ms=float(decompression_ms),
        lossless=bool(lossless),
        exact_reconstruction=exact,
        numerically_exact=numerically_exact,
    )
