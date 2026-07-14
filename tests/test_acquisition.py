import numpy as np
import pytest

from src.acquisition.simulator import AcquisitionEngine, AcquisitionState
from src.utils.exceptions import AcquisitionError, EmptySignalError


def test_signal_vide_refuse():
    with pytest.raises(EmptySignalError):
        AcquisitionEngine(np.array([]), fs=360)


def test_vitesse_invalide(synthetic_ecg, fs):
    with pytest.raises(AcquisitionError):
        AcquisitionEngine(synthetic_ecg, fs=fs, speed_factor=0)


def test_pas_d_emission_avant_demarrage(synthetic_ecg, fs):
    e = AcquisitionEngine(synthetic_ecg, fs)
    assert e.tick(100).size == 0            # etat IDLE


def test_pas_de_derive_temporelle(fs):
    """30 ms a 360 Hz = 10,8 echantillons : la dette fractionnaire evite la derive."""
    e = AcquisitionEngine(np.arange(10000, dtype=float), fs=fs)
    e.start()
    for _ in range(100):
        e.tick(30)
    attendu = int(100 * 0.030 * fs)         # 1080
    assert abs(e.cursor - attendu) <= 1


def test_pause_et_reprise(synthetic_ecg, fs):
    e = AcquisitionEngine(synthetic_ecg, fs)
    e.start()
    e.tick(100)
    position = e.cursor
    e.pause()
    e.tick(100)
    assert e.cursor == position             # rien ne bouge en pause
    e.resume()
    e.tick(100)
    assert e.cursor > position


def test_stop_remet_a_zero(synthetic_ecg, fs):
    e = AcquisitionEngine(synthetic_ecg, fs)
    e.start(); e.tick(500); e.stop()
    assert e.cursor == 0 and len(e.buffer) == 0


def test_etat_finished_en_fin_de_signal(fs):
    e = AcquisitionEngine(np.arange(100, dtype=float), fs=fs)
    e.start()
    for _ in range(50):
        e.tick(100)
    assert e.state is AcquisitionState.FINISHED
    assert e.progress == 1.0


def test_le_tampon_ne_depasse_jamais_sa_capacite(synthetic_ecg, fs):
    """Distinction signal complet / tampon visible."""
    e = AcquisitionEngine(synthetic_ecg, fs, buffer_seconds=2.0)
    e.start()
    for _ in range(300):
        e.tick(30)
    assert len(e.buffer) <= e.buffer.capacity
    assert e.visible_signal().size <= int(2.0 * fs)


def test_facteur_de_vitesse(synthetic_ecg, fs):
    lent = AcquisitionEngine(synthetic_ecg, fs, speed_factor=1.0)
    rapide = AcquisitionEngine(synthetic_ecg, fs, speed_factor=4.0)
    lent.start(); rapide.start()
    lent.tick(100); rapide.tick(100)
    assert rapide.cursor > lent.cursor
