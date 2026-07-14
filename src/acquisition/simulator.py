"""Simulation d'une acquisition ECG temps reel.

Choix technique defendu en soutenance : QTimer, pas QThread.
Le signal est deja entierement en memoire, il n'y a aucune entree/sortie
bloquante. Un QThread n'apporterait donc rien et ajouterait de la complexite
(synchronisation, arret propre) impossible a justifier.

Le QTimer se declenche toutes les `interval_ms` et demande au moteur combien
d'echantillons "seraient arrives" pendant cet intervalle. L'interface reste
fluide car chaque tick est tres court.

La classe `AcquisitionEngine` ci-dessous ne depend PAS de PyQt : elle est
testable sans interface graphique. `EcgSimulator` n'est qu'une enveloppe Qt.
"""

from enum import Enum
from typing import Optional

import numpy as np

from src.acquisition.circular_buffer import CircularBuffer
from src.utils.exceptions import AcquisitionError, EmptySignalError


class AcquisitionState(Enum):
    IDLE = "idle"
    RUNNING = "running"
    PAUSED = "paused"
    FINISHED = "finished"


class AcquisitionEngine:
    """Moteur d'acquisition, pur Python : aucune dependance a PyQt."""

    def __init__(self, signal: np.ndarray, fs: float,
                 buffer_seconds: float = 5.0, speed_factor: float = 1.0):
        signal = np.asarray(signal, dtype=np.float64).ravel()
        if signal.size == 0:
            raise EmptySignalError("Impossible de simuler une acquisition sur un signal vide.")
        if fs <= 0:
            raise AcquisitionError("La frequence d'echantillonnage doit etre positive.")
        if speed_factor <= 0:
            raise AcquisitionError("Le facteur de vitesse doit etre strictement positif.")

        self.signal = signal
        self.fs = float(fs)
        self.speed_factor = float(speed_factor)
        self.buffer = CircularBuffer(max(1, int(buffer_seconds * fs)))
        self.state = AcquisitionState.IDLE
        self._cursor = 0          # index du prochain echantillon a emettre
        self._sample_debt = 0.0   # fraction d'echantillon reportee d'un tick a l'autre

    @property
    def cursor(self) -> int:
        return self._cursor

    @property
    def progress(self) -> float:
        return self._cursor / self.signal.size

    def start(self) -> None:
        if self.state is AcquisitionState.FINISHED:
            self.reset()
        self.state = AcquisitionState.RUNNING

    def pause(self) -> None:
        if self.state is AcquisitionState.RUNNING:
            self.state = AcquisitionState.PAUSED

    def resume(self) -> None:
        if self.state is AcquisitionState.PAUSED:
            self.state = AcquisitionState.RUNNING

    def stop(self) -> None:
        self.state = AcquisitionState.IDLE
        self.reset()

    def reset(self) -> None:
        self._cursor = 0
        self._sample_debt = 0.0
        self.buffer.clear()

    def tick(self, elapsed_ms: float) -> np.ndarray:
        """Fait avancer l'acquisition de `elapsed_ms` millisecondes.

        Retourne les echantillons "acquis" pendant cet intervalle et les pousse
        dans le tampon circulaire. Le nombre d'echantillons est rarement entier
        (ex. 30 ms a 360 Hz = 10,8 echantillons) : on cumule la partie
        fractionnaire dans `_sample_debt` pour ne pas deriver dans le temps.
        """
        if self.state is not AcquisitionState.RUNNING:
            return np.array([], dtype=np.float64)

        exact = (elapsed_ms / 1000.0) * self.fs * self.speed_factor + self._sample_debt
        n = int(exact)
        self._sample_debt = exact - n

        if n <= 0:
            return np.array([], dtype=np.float64)

        end = min(self._cursor + n, self.signal.size)
        chunk = self.signal[self._cursor:end]
        self._cursor = end
        self.buffer.extend(chunk)

        if self._cursor >= self.signal.size:
            self.state = AcquisitionState.FINISHED

        return chunk

    def visible_signal(self) -> np.ndarray:
        """Ce que l'utilisateur voit : uniquement le contenu du tampon."""
        return self.buffer.snapshot()

    def visible_time(self) -> np.ndarray:
        return self.buffer.time_axis(self.fs)


def build_qt_simulator():
    """Fabrique la classe Qt a la demande.

    L'import de PyQt6 est fait ici et non au niveau du module : les tests et le
    script CLI peuvent ainsi utiliser AcquisitionEngine sans avoir Qt installe.
    """
    from PyQt6.QtCore import QObject, QTimer, pyqtSignal

    class EcgSimulator(QObject):
        """Enveloppe Qt : un QTimer pilote le moteur d'acquisition."""

        samples_ready = pyqtSignal(np.ndarray)   # nouveaux echantillons
        buffer_updated = pyqtSignal(np.ndarray, np.ndarray)  # (temps, valeurs)
        finished = pyqtSignal()
        state_changed = pyqtSignal(str)

        def __init__(self, engine: AcquisitionEngine, interval_ms: int = 30, parent=None):
            super().__init__(parent)
            self.engine = engine
            self.interval_ms = int(interval_ms)
            self._timer = QTimer(self)
            self._timer.setInterval(self.interval_ms)
            self._timer.timeout.connect(self._on_tick)

        def _on_tick(self) -> None:
            chunk = self.engine.tick(self.interval_ms)
            if chunk.size:
                self.samples_ready.emit(chunk)
                self.buffer_updated.emit(self.engine.visible_time(),
                                         self.engine.visible_signal())
            if self.engine.state is AcquisitionState.FINISHED:
                self._timer.stop()
                self.state_changed.emit(self.engine.state.value)
                self.finished.emit()

        def start(self) -> None:
            self.engine.start()
            self._timer.start()
            self.state_changed.emit(self.engine.state.value)

        def pause(self) -> None:
            self.engine.pause()
            self._timer.stop()
            self.state_changed.emit(self.engine.state.value)

        def resume(self) -> None:
            self.engine.resume()
            self._timer.start()
            self.state_changed.emit(self.engine.state.value)

        def stop(self) -> None:
            self._timer.stop()
            self.engine.stop()
            self.state_changed.emit(self.engine.state.value)
            self.buffer_updated.emit(self.engine.visible_time(),
                                     self.engine.visible_signal())

        def set_speed(self, factor: float) -> None:
            if factor > 0:
                self.engine.speed_factor = float(factor)

    return EcgSimulator
