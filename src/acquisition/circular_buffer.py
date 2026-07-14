"""Tampon circulaire.

Un vrai systeme d'acquisition ne garde pas tout en memoire : il conserve une
fenetre glissante des derniers echantillons. On reproduit ce comportement avec
un buffer de taille fixe, ecrit en anneau : quand on arrive au bout, on repart
au debut en ecrasant les plus vieux echantillons.

Cout d'insertion : O(1). Aucune reallocation, aucun decalage de tableau.
"""

import numpy as np

from src.utils.exceptions import EmptySignalError


class CircularBuffer:
    """Tampon FIFO de taille fixe pour les echantillons ECG."""

    def __init__(self, capacity: int):
        if capacity <= 0:
            raise EmptySignalError("La capacite du tampon doit etre strictement positive.")
        self.capacity = int(capacity)
        self._data = np.zeros(self.capacity, dtype=np.float64)
        self._write_index = 0   # ou ecrire le prochain echantillon
        self._size = 0          # nombre d'echantillons valides (<= capacity)
        self._total_written = 0 # compteur total, sert d'axe temporel

    def __len__(self) -> int:
        return self._size

    @property
    def is_full(self) -> bool:
        return self._size == self.capacity

    @property
    def total_written(self) -> int:
        return self._total_written

    def push(self, value: float) -> None:
        """Insere un echantillon."""
        self._data[self._write_index] = float(value)
        self._write_index = (self._write_index + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)
        self._total_written += 1

    def extend(self, values: np.ndarray) -> None:
        """Insere plusieurs echantillons (le simulateur en envoie par paquets)."""
        for v in np.asarray(values, dtype=np.float64).ravel():
            self.push(v)

    def snapshot(self) -> np.ndarray:
        """Contenu du tampon dans l'ordre chronologique (du plus ancien au plus recent)."""
        if self._size < self.capacity:
            return self._data[: self._size].copy()
        # Le tampon a boucle : on recolle la fin et le debut.
        return np.concatenate(
            (self._data[self._write_index:], self._data[: self._write_index])
        )

    def time_axis(self, fs: float) -> np.ndarray:
        """Axe des temps absolu correspondant au snapshot, en secondes."""
        end = self._total_written
        start = end - self._size
        return np.arange(start, end, dtype=np.float64) / float(fs)

    def clear(self) -> None:
        self._data.fill(0.0)
        self._write_index = 0
        self._size = 0
        self._total_written = 0
