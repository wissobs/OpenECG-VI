"""Mesure des tailles en octets.

Regle centrale du projet : une taille compressee n'est valide que si elle
correspond a un objet `bytes` reellement produit. On ne compte jamais des
coefficients non nuls en pretendant que c'est une taille.
"""

import numpy as np


def array_nbytes(array: np.ndarray) -> int:
    """Taille reelle du tableau NumPy en memoire (octets utiles)."""
    return int(array.nbytes)


def payload_nbytes(blob: bytes) -> int:
    """Taille reelle du buffer serialise."""
    return len(blob)
