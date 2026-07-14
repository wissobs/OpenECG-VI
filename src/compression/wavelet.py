"""Methode 3 : compression avec perte par transformee en ondelettes (DWT).

Chaine :
    signal -> DWT (db4, niveau 4) -> seuillage des coefficients
           -> stockage SPARSE reel -> reconstruction (IDWT) -> evaluation

POURQUOI LES ONDELETTES POUR L'ECG ?
Un ECG n'est pas stationnaire : le QRS est une transition breve et brutale,
les ondes P et T sont lentes et etalees. Une transformee de Fourier represente
mal ce type de signal (elle donne une information frequentielle, mais perd la
localisation temporelle). La DWT donne une representation temps-frequence :
peu de coefficients de forte amplitude portent l'essentiel de l'energie, et une
majorite de petits coefficients ne codent que du bruit. On les supprime.
On choisit db4 parce que sa forme d'onde ressemble morphologiquement au
complexe QRS : peu de coefficients suffisent a le representer.

PIEGE CENTRAL, explicitement signale dans le cahier des charges :
mettre des coefficients a zero NE COMPRESSE RIEN. Le tableau a toujours la
meme taille en memoire. Il faut definir une representation REELLEMENT
STOCKABLE. C'est ce que fait ce module :

    - valeurs des coefficients conservees, en float32 (au lieu de float64 :
      la precision d'un float32 est tres superieure au bruit d'un ECG) ;
    - indices de ces coefficients, en uint32 ;
    - en-tete JSON avec tout ce qui est necessaire a la reconstruction :
      ondelette, niveau, mode, longueurs de chaque niveau de coefficients,
      longueur du signal, seuil applique ;
    - le tout passe dans zlib (les indices croissants se compressent tres bien).

La taille compressee est alors `len(blob)` : un vrai buffer, defendable.
"""

from typing import Any, Dict, List, Optional

import zlib

import numpy as np
import pywt

from src.compression.base import CompressedPayload, Codec, pack, register, unpack
from src.utils.exceptions import EmptySignalError, InvalidCompressionParameterError


def universal_threshold(coeffs_detail: np.ndarray) -> float:
    """Seuil universel de Donoho-Johnstone : sigma * sqrt(2 * ln N).

    sigma (l'ecart-type du bruit) est estime de facon robuste a partir des
    coefficients de detail les plus fins : median(|c|) / 0,6745. On utilise la
    mediane et non l'ecart-type car elle est insensible aux quelques
    coefficients de forte amplitude qui correspondent aux QRS (ce sont du
    signal, pas du bruit).
    """
    n = coeffs_detail.size
    if n == 0:
        return 0.0
    sigma = np.median(np.abs(coeffs_detail)) / 0.6745
    return float(sigma * np.sqrt(2.0 * np.log(max(n, 2))))


def _threshold_value(coeffs: List[np.ndarray], strategy: str,
                     value: Optional[float]) -> float:
    if strategy == "universal":
        return universal_threshold(coeffs[-1])       # details les plus fins
    if strategy == "absolute":
        if value is None or value < 0:
            raise InvalidCompressionParameterError(
                "Le seuil absolu doit etre un nombre positif ou nul."
            )
        return float(value)
    if strategy == "percentile":
        # value = pourcentage de coefficients a SUPPRIMER (ex. 90 -> on garde 10 %)
        if value is None or not 0 <= value < 100:
            raise InvalidCompressionParameterError(
                "Le percentile doit etre compris entre 0 et 100 (exclu)."
            )
        allc = np.concatenate([np.abs(c).ravel() for c in coeffs[1:]])
        return float(np.percentile(allc, value)) if allc.size else 0.0
    raise InvalidCompressionParameterError(
        f"Strategie de seuil inconnue : '{strategy}' "
        f"(attendu : universal, absolute ou percentile)."
    )


class WaveletCodec(Codec):
    name = "dwt"
    lossless = False

    def compress(self, signal: np.ndarray, wavelet: str = "db4", level: int = 4,
                 threshold_mode: str = "soft", threshold_strategy: str = "universal",
                 threshold_value: Optional[float] = None,
                 keep_approximation: bool = True, **params: Any) -> CompressedPayload:
        x = np.asarray(signal, dtype=np.float64).ravel()
        if x.size == 0:
            raise EmptySignalError("Compression DWT impossible sur un signal vide.")
        if threshold_mode not in ("soft", "hard"):
            raise InvalidCompressionParameterError(
                f"Mode de seuillage inconnu : '{threshold_mode}' (attendu : soft ou hard)."
            )

        max_level = pywt.dwt_max_level(x.size, pywt.Wavelet(wavelet).dec_len)
        if level < 1:
            raise InvalidCompressionParameterError("Le niveau de decomposition doit valoir au moins 1.")
        if level > max_level:
            raise InvalidCompressionParameterError(
                f"Niveau {level} trop eleve pour ce signal : maximum {max_level} "
                f"({x.size} echantillons, ondelette '{wavelet}')."
            )

        coeffs = pywt.wavedec(x, wavelet, level=level)   # [cA_n, cD_n, ..., cD_1]
        thr = _threshold_value(coeffs, threshold_strategy, threshold_value)

        # On ne seuille QUE les details. Les coefficients d'approximation
        # portent la forme generale du battement : les supprimer detruirait le
        # signal, pour un gain de place negligeable (ils sont peu nombreux).
        processed = [coeffs[0].copy()] if keep_approximation else [
            pywt.threshold(coeffs[0], thr, mode=threshold_mode)
        ]
        for c in coeffs[1:]:
            processed.append(pywt.threshold(c, thr, mode=threshold_mode))

        lengths = [int(c.size) for c in processed]
        flat = np.concatenate(processed)

        # --- Serialisation SPARSE : c'est ici que la compression a lieu ---
        nz = np.flatnonzero(flat)                        # positions conservees
        values = flat[nz].astype(np.float32)             # valeurs conservees
        indices = nz.astype(np.uint32)

        body = zlib.compress(indices.tobytes() + values.tobytes(), 9)

        header: Dict[str, Any] = {
            "method": self.name,
            "wavelet": wavelet,
            "level": int(level),
            "mode": threshold_mode,
            "strategy": threshold_strategy,
            "threshold": float(thr),
            "lengths": lengths,          # pour redecouper les niveaux
            "total": int(flat.size),
            "n_kept": int(nz.size),
            "signal_len": int(x.size),   # wavedec/waverec peut ajouter 1 echantillon
            "value_dtype": "float32",
            "index_dtype": "uint32",
        }
        blob = pack(header, body)

        sparsity = 1.0 - (nz.size / flat.size) if flat.size else 0.0
        return CompressedPayload(
            self.name, blob,
            meta={
                "lossless": False,
                "wavelet": wavelet,
                "level": int(level),
                "threshold": float(thr),
                "threshold_mode": threshold_mode,
                "n_coefficients_total": int(flat.size),
                "n_coefficients_kept": int(nz.size),
                "sparsity": float(sparsity),
            },
        )

    def decompress(self, payload: CompressedPayload) -> np.ndarray:
        header, body = unpack(payload.blob)
        raw = zlib.decompress(body)

        n_kept = header["n_kept"]
        idx_bytes = n_kept * np.dtype(np.uint32).itemsize
        indices = np.frombuffer(raw[:idx_bytes], dtype=np.uint32, count=n_kept)
        values = np.frombuffer(raw[idx_bytes:], dtype=np.float32, count=n_kept)

        # Reconstruction du vecteur plat complet : les positions absentes valent 0.
        flat = np.zeros(header["total"], dtype=np.float64)
        flat[indices] = values.astype(np.float64)

        # Redecoupage en liste de coefficients par niveau.
        coeffs, start = [], 0
        for length in header["lengths"]:
            coeffs.append(flat[start:start + length])
            start += length

        rec = pywt.waverec(coeffs, header["wavelet"])
        # waverec peut renvoyer un echantillon de plus (longueur impaire).
        return np.asarray(rec[: header["signal_len"]], dtype=np.float64)


register(WaveletCodec())
