"""Banc de comparaison des methodes de compression.

Regle d'honnetete experimentale : toutes les methodes sont evaluees sur
EXACTEMENT le meme vecteur d'entree, dans le meme processus, avec le meme
protocole de mesure du temps. Sans cela, la comparaison n'a aucune valeur.

Mesure du temps : `time.perf_counter()` (horloge monotone haute resolution) et
moyenne sur `repeats` executions, car une mesure unique est bruitee par
l'ordonnanceur du systeme d'exploitation.
"""

import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.compression.base import get_codec
from src.evaluation.metrics import Metrics, compute_metrics
from src.utils.logging_setup import get_logger
from src.utils.sizing import array_nbytes

logger = get_logger(__name__)

# Import necessaire pour peupler le registre des codecs.
import src.compression.delta        # noqa: F401
import src.compression.zlib_codec   # noqa: F401
import src.compression.wavelet      # noqa: F401


@dataclass
class MethodRun:
    metrics: Metrics
    reconstructed: np.ndarray
    payload_meta: Dict[str, Any]


def run_method(signal: np.ndarray, method: str, repeats: int = 5,
               **params: Any) -> MethodRun:
    """Compresse, decompresse, chronometre et evalue une methode."""
    codec = get_codec(method)
    x = np.asarray(signal)
    original_bytes = array_nbytes(x)

    comp_times, decomp_times = [], []
    payload = None
    reconstructed = None
    for _ in range(max(1, repeats)):
        t0 = time.perf_counter()
        payload = codec.compress(x, **params)
        t1 = time.perf_counter()
        reconstructed = codec.decompress(payload)
        t2 = time.perf_counter()
        comp_times.append((t1 - t0) * 1000.0)
        decomp_times.append((t2 - t1) * 1000.0)

    metrics = compute_metrics(
        method=method,
        original=x,
        reconstructed=reconstructed,
        original_bytes=original_bytes,
        compressed_bytes=payload.nbytes,
        compression_ms=float(np.mean(comp_times)),
        decompression_ms=float(np.mean(decomp_times)),
        lossless=codec.lossless,
    )
    return MethodRun(metrics=metrics, reconstructed=reconstructed,
                     payload_meta=payload.meta)


class Comparator:
    """Execute plusieurs methodes sur le meme signal et produit le tableau."""

    def __init__(self, repeats: int = 5, prd_quality_threshold: float = 5.0):
        self.repeats = repeats
        # Seuil de qualite utilise pour le "meilleur compromis". Il est explicite
        # et modifiable : ce n'est pas une verite absolue.
        self.prd_quality_threshold = prd_quality_threshold
        self.runs: Dict[str, MethodRun] = {}

    def run(self, signal: np.ndarray,
            methods: Optional[List[str]] = None,
            method_params: Optional[Dict[str, Dict[str, Any]]] = None) -> Dict[str, MethodRun]:
        methods = methods or ["delta", "delta_zlib", "zlib", "dwt"]
        method_params = method_params or {}
        self.runs = {}
        for m in methods:
            params = method_params.get(m, {})
            self.runs[m] = run_method(signal, m, repeats=self.repeats, **params)
            logger.info("Methode %-11s -> CR=%.2f  PRD=%.3f%%",
                        m, self.runs[m].metrics.compression_ratio,
                        self.runs[m].metrics.prd_percent)
        return self.runs

    def to_dataframe(self) -> pd.DataFrame:
        rows = []
        for m, run in self.runs.items():
            k = run.metrics
            rows.append({
                "Methode": m,
                "Taille originale (o)": k.original_bytes,
                "Taille compressee (o)": k.compressed_bytes,
                "CR": round(k.compression_ratio, 3),
                "Reduction (%)": round(k.reduction_percent, 2),
                "RMSE (mV)": round(k.rmse, 6),
                "PRD (%)": round(k.prd_percent, 4),
                "Compression (ms)": round(k.compression_ms, 3),
                "Decompression (ms)": round(k.decompression_ms, 3),
                "Sans perte": ("exacte" if k.exact_reconstruction
                               else ("exacte (arrondi machine)" if k.numerically_exact
                                     else "avec perte")),
            })
        return pd.DataFrame(rows)

    def conclude(self) -> Dict[str, Any]:
        """Conclusion automatique PRUDENTE.

        On ne designe jamais une methode "universellement meilleure" : on
        indique qui gagne selon chaque critere, et on rappelle le compromis.
        """
        if not self.runs:
            return {}

        best_cr = max(self.runs.items(), key=lambda kv: kv[1].metrics.compression_ratio)
        best_fidelity = min(self.runs.items(), key=lambda kv: kv[1].metrics.prd_percent)
        fastest = min(self.runs.items(),
                      key=lambda kv: kv[1].metrics.compression_ms + kv[1].metrics.decompression_ms)

        # Meilleur compromis : parmi les methodes qui respectent le seuil de
        # qualite, celle qui compresse le plus.
        acceptable = {k: v for k, v in self.runs.items()
                      if v.metrics.prd_percent <= self.prd_quality_threshold}
        if acceptable:
            trade_off = max(acceptable.items(),
                            key=lambda kv: kv[1].metrics.compression_ratio)[0]
            trade_off_note = (
                f"Parmi les methodes dont le PRD reste sous "
                f"{self.prd_quality_threshold} %, '{trade_off}' offre le meilleur "
                f"taux de compression."
            )
        else:
            trade_off = None
            trade_off_note = (
                f"Aucune methode ne respecte le seuil de qualite de "
                f"{self.prd_quality_threshold} % de PRD sur ce signal."
            )

        lossless = [k for k, v in self.runs.items() if v.metrics.numerically_exact]

        return {
            "meilleure_reduction": best_cr[0],
            "meilleure_reduction_cr": round(best_cr[1].metrics.compression_ratio, 3),
            "meilleure_fidelite": best_fidelity[0],
            "meilleure_fidelite_prd": round(best_fidelity[1].metrics.prd_percent, 4),
            "plus_rapide": fastest[0],
            "methodes_sans_perte": lossless,
            "meilleur_compromis": trade_off,
            "seuil_prd_utilise": self.prd_quality_threshold,
            "commentaire": (
                trade_off_note + " "
                "Le choix final depend de l'usage : une reconstruction exacte est "
                "necessaire pour un archivage a valeur legale, alors qu'une perte "
                "controlee est acceptable pour de la transmission ou du "
                "pre-traitement. Aucune methode n'est meilleure dans l'absolu."
            ),
        }
