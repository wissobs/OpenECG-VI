"""Trois graphiques PyQtGraph : signal original, pretraite, reconstruit.

PyQtGraph plutot que Matplotlib pour le temps reel : il dessine via OpenGL/Qt
et supporte des rafraichissements a 30 Hz sans saccade, la ou Matplotlib
redessine toute la figure a chaque appel et s'effondre.

Regle de fluidite : on ne recree JAMAIS une courbe a chaque rafraichissement.
On appelle `setData()` sur des objets de courbe crees une seule fois.
"""

import numpy as np
import pyqtgraph as pg
from PyQt6.QtWidgets import QVBoxLayout, QWidget

pg.setConfigOptions(antialias=True, background="w", foreground="k")

_COLORS = {"original": "#1f77b4", "filtered": "#2ca02c",
           "reconstructed": "#d62728", "peaks": "#ff7f0e"}


class PlotPanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)

        self.plot_original = self._make_plot("Signal ECG original (acquisition temps reel)")
        self.plot_filtered = self._make_plot("Signal pretraite (passe-bande 0,5 - 40 Hz)")
        self.plot_reconstructed = self._make_plot("Signal reconstruit apres compression")

        # Les courbes sont creees une fois pour toutes.
        self.curve_original = self.plot_original.plot(pen=pg.mkPen(_COLORS["original"], width=1))
        self.curve_filtered = self.plot_filtered.plot(pen=pg.mkPen(_COLORS["filtered"], width=1))
        self.curve_reference = self.plot_reconstructed.plot(
            pen=pg.mkPen(_COLORS["original"], width=1, style=pg.QtCore.Qt.PenStyle.DashLine),
            name="original")
        self.curve_reconstructed = self.plot_reconstructed.plot(
            pen=pg.mkPen(_COLORS["reconstructed"], width=1), name="reconstruit")

        # Marqueurs des pics R (bonus QRS).
        self.scatter_peaks = pg.ScatterPlotItem(size=8, brush=pg.mkBrush(_COLORS["peaks"]))
        self.plot_filtered.addItem(self.scatter_peaks)

        for p in (self.plot_original, self.plot_filtered, self.plot_reconstructed):
            layout.addWidget(p)

        # Les axes x sont lies : zoomer sur l'un zoome sur les autres.
        self.plot_filtered.setXLink(self.plot_original)
        self.plot_reconstructed.setXLink(self.plot_original)

    def _make_plot(self, title: str) -> pg.PlotWidget:
        p = pg.PlotWidget(title=title)
        p.showGrid(x=True, y=True, alpha=0.25)
        p.setLabel("bottom", "Temps", units="s")
        p.setLabel("left", "Amplitude", units="mV")
        p.setMinimumHeight(150)
        return p

    def update_realtime(self, t: np.ndarray, y: np.ndarray) -> None:
        """Appele a chaque tick du QTimer : doit rester tres rapide."""
        self.curve_original.setData(t, y)

    def show_original(self, t: np.ndarray, y: np.ndarray) -> None:
        self.curve_original.setData(t, y)
        self.plot_original.enableAutoRange()

    def show_filtered(self, t: np.ndarray, y: np.ndarray) -> None:
        self.curve_filtered.setData(t, y)
        self.plot_filtered.enableAutoRange()

    def show_reconstructed(self, t: np.ndarray, reference: np.ndarray,
                           reconstructed: np.ndarray) -> None:
        """Superpose reference et reconstruction : la comparaison visuelle est directe."""
        self.curve_reference.setData(t, reference)
        self.curve_reconstructed.setData(t, reconstructed)
        self.plot_reconstructed.enableAutoRange()

    def show_r_peaks(self, t_peaks: np.ndarray, y_peaks: np.ndarray) -> None:
        self.scatter_peaks.setData(t_peaks, y_peaks)

    def clear_all(self) -> None:
        for c in (self.curve_original, self.curve_filtered,
                  self.curve_reference, self.curve_reconstructed):
            c.setData([], [])
        self.scatter_peaks.setData([], [])
