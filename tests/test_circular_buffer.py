import numpy as np
import pytest

from src.acquisition.circular_buffer import CircularBuffer
from src.utils.exceptions import EmptySignalError


def test_capacite_invalide():
    with pytest.raises(EmptySignalError):
        CircularBuffer(0)


def test_remplissage_partiel():
    buf = CircularBuffer(10)
    buf.extend(np.arange(4))
    assert len(buf) == 4
    assert not buf.is_full
    np.testing.assert_allclose(buf.snapshot(), [0, 1, 2, 3])


def test_comportement_fifo_apres_bouclage():
    """Le tampon ecrase les plus vieux echantillons : c'est le coeur du test."""
    buf = CircularBuffer(5)
    buf.extend(np.arange(8))          # 0..7 dans un tampon de 5
    assert buf.is_full
    assert len(buf) == 5
    # On doit voir les 5 DERNIERS, en ordre chronologique.
    np.testing.assert_allclose(buf.snapshot(), [3, 4, 5, 6, 7])
    assert buf.total_written == 8


def test_axe_temporel_absolu():
    buf = CircularBuffer(3)
    buf.extend(np.arange(5))
    t = buf.time_axis(fs=10.0)
    np.testing.assert_allclose(t, [0.2, 0.3, 0.4])   # echantillons 2,3,4 a 10 Hz


def test_clear():
    buf = CircularBuffer(4)
    buf.extend(np.arange(4))
    buf.clear()
    assert len(buf) == 0 and buf.total_written == 0
