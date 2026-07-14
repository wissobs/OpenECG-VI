"""Contrat commun a toutes les methodes de compression.

C'est la piece centrale du projet. Toutes les methodes produisent le meme
objet `CompressedPayload`, dont la taille compressee est TOUJOURS la longueur
d'un objet `bytes` reellement construit.

Consequence : on ne peut pas tricher. Mettre des coefficients d'ondelettes a
zero ne reduit aucune taille tant qu'on ne les a pas retires de la
serialisation. C'est exactement le piege signale dans le cahier des charges.

Format de serialisation commun (le meme en-tete pour les trois methodes) :

    [4 octets : longueur de l'en-tete JSON, uint32 little-endian]
    [en-tete JSON en UTF-8 : methode, dtype, forme, parametres...]
    [charge utile binaire]

L'en-tete est compte dans la taille compressee : c'est honnete, car sans lui
la reconstruction est impossible.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict

import json
import struct

import numpy as np

from src.utils.exceptions import UnknownCompressionMethodError

_HEADER_LEN_FORMAT = "<I"           # uint32 little-endian
_HEADER_LEN_SIZE = struct.calcsize(_HEADER_LEN_FORMAT)


@dataclass
class CompressedPayload:
    """Resultat d'une compression : un buffer d'octets et sa description."""

    method: str
    blob: bytes
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def nbytes(self) -> int:
        """Taille compressee REELLE, en octets."""
        return len(self.blob)


def pack(header: Dict[str, Any], body: bytes) -> bytes:
    """Assemble en-tete JSON + charge utile en un seul buffer."""
    raw_header = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return struct.pack(_HEADER_LEN_FORMAT, len(raw_header)) + raw_header + body


def unpack(blob: bytes) -> tuple[Dict[str, Any], bytes]:
    """Operation inverse de `pack`."""
    if len(blob) < _HEADER_LEN_SIZE:
        raise ValueError("Buffer compresse corrompu : en-tete tronque.")
    (header_len,) = struct.unpack(_HEADER_LEN_FORMAT, blob[:_HEADER_LEN_SIZE])
    start = _HEADER_LEN_SIZE
    end = start + header_len
    header = json.loads(blob[start:end].decode("utf-8"))
    return header, blob[end:]


class Codec(ABC):
    """Interface implementee par les trois methodes."""

    name: str = "abstract"
    lossless: bool = True

    @abstractmethod
    def compress(self, signal: np.ndarray, **params) -> CompressedPayload:
        ...

    @abstractmethod
    def decompress(self, payload: CompressedPayload) -> np.ndarray:
        ...


_REGISTRY: Dict[str, Codec] = {}


def register(codec: Codec) -> Codec:
    _REGISTRY[codec.name] = codec
    return codec


def get_codec(name: str) -> Codec:
    if name not in _REGISTRY:
        raise UnknownCompressionMethodError(
            f"Methode de compression inconnue : '{name}'. "
            f"Methodes disponibles : {', '.join(sorted(_REGISTRY))}."
        )
    return _REGISTRY[name]


def available_methods() -> list[str]:
    return sorted(_REGISTRY)
