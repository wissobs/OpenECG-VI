"""Methode 2 : compression sans perte avec zlib.

zlib = DEFLATE = LZ77 (repetitions) + Huffman (entropie).
La reconstruction est strictement identique a l'original : on le verifie par un
test (`np.array_equal`).

POINT CRITIQUE, deuxieme question classique du jury :
"Pourquoi zlib est-il peu performant sur des donnees flottantes ?"

Un float64 IEEE-754 se decompose en signe (1 bit), exposant (11 bits) et
mantisse (52 bits). Sur un signal ECG, les exposants se ressemblent, mais les
bits de poids faible de la mantisse encodent le bruit de mesure : ils sont
quasi aleatoires. zlib cherche des motifs qui se repetent -- il n'en trouve
presque aucun dans ces octets, et le CR retombe autour de 1,0.

Sur les entiers 11 bits du convertisseur MIT-BIH (dtype int16), au contraire,
les octets de poids fort sont fortement redondants d'un echantillon a l'autre :
zlib trouve des motifs et compresse reellement.

C'est pour cette raison que le projet compresse les DEUX representations
(int16 brut et float64 physique) et compare : le contraste est le resultat
experimental le plus interessant du travail.
"""

from typing import Any, Dict

import zlib

import numpy as np

from src.compression.base import CompressedPayload, Codec, pack, register, unpack
from src.utils.exceptions import EmptySignalError, InvalidCompressionParameterError


class ZlibCodec(Codec):
    name = "zlib"
    lossless = True

    def compress(self, signal: np.ndarray, level: int = 9, **params: Any) -> CompressedPayload:
        x = np.asarray(signal).ravel()
        if x.size == 0:
            raise EmptySignalError("Compression zlib impossible sur un signal vide.")
        if not 0 <= level <= 9:
            raise InvalidCompressionParameterError(
                f"Niveau zlib invalide : {level} (attendu entre 0 et 9)."
            )
        body = zlib.compress(x.tobytes(), level)
        # On conserve dtype, forme et taille : sans eux, impossible de
        # reconstruire le tableau NumPy.
        header: Dict[str, Any] = {
            "method": self.name,
            "dtype": str(x.dtype),
            "n": int(x.size),
            "level": int(level),
        }
        return CompressedPayload(self.name, pack(header, body),
                                 meta={"lossless": True, "level": int(level)})

    def decompress(self, payload: CompressedPayload) -> np.ndarray:
        header, body = unpack(payload.blob)
        raw = zlib.decompress(body)
        return np.frombuffer(raw, dtype=np.dtype(header["dtype"]),
                             count=header["n"]).copy()


register(ZlibCodec())
