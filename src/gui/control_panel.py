"""Panneau de controle : selection, boutons, parametres."""

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import (QComboBox, QDoubleSpinBox, QFormLayout, QGridLayout,
                             QGroupBox, QLabel, QPushButton, QSpinBox,
                             QVBoxLayout, QWidget)

from src.acquisition.record_loader import SUGGESTED_RECORDS


class ControlPanel(QWidget):
    load_requested = pyqtSignal()
    start_requested = pyqtSignal()
    pause_requested = pyqtSignal()
    stop_requested = pyqtSignal()
    preprocess_requested = pyqtSignal()
    compress_requested = pyqtSignal()
    compare_requested = pyqtSignal()
    qrs_requested = pyqtSignal()
    adaptive_requested = pyqtSignal()
    export_requested = pyqtSignal()
    speed_changed = pyqtSignal(float)

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)

        # --- Enregistrement ---
        rec_box = QGroupBox("1. Enregistrement MIT-BIH")
        rec_form = QFormLayout(rec_box)
        self.record_combo = QComboBox()
        self.record_combo.setEditable(True)     # on peut taper un autre numero
        self.record_combo.addItems(SUGGESTED_RECORDS)
        self.channel_spin = QSpinBox()
        self.channel_spin.setRange(0, 1)
        self.segment_spin = QDoubleSpinBox()
        self.segment_spin.setRange(1.0, 1800.0)
        self.segment_spin.setValue(10.0)
        self.segment_spin.setSuffix(" s")
        self.btn_load = QPushButton("Charger")
        rec_form.addRow("Enregistrement :", self.record_combo)
        rec_form.addRow("Canal :", self.channel_spin)
        rec_form.addRow("Segment analyse :", self.segment_spin)
        rec_form.addRow(self.btn_load)
        layout.addWidget(rec_box)

        # --- Acquisition ---
        acq_box = QGroupBox("2. Acquisition simulee")
        acq_grid = QGridLayout(acq_box)
        self.btn_start = QPushButton("Demarrer")
        self.btn_pause = QPushButton("Pause")
        self.btn_stop = QPushButton("Arreter")
        self.speed_spin = QDoubleSpinBox()
        self.speed_spin.setRange(0.1, 50.0)
        self.speed_spin.setValue(1.0)
        self.speed_spin.setSingleStep(0.5)
        self.speed_spin.setSuffix(" x")
        acq_grid.addWidget(self.btn_start, 0, 0)
        acq_grid.addWidget(self.btn_pause, 0, 1)
        acq_grid.addWidget(self.btn_stop, 0, 2)
        acq_grid.addWidget(QLabel("Vitesse :"), 1, 0)
        acq_grid.addWidget(self.speed_spin, 1, 1, 1, 2)
        layout.addWidget(acq_box)

        # --- Pretraitement ---
        pre_box = QGroupBox("3. Pretraitement")
        pre_form = QFormLayout(pre_box)
        self.low_spin = QDoubleSpinBox()
        self.low_spin.setRange(0.05, 10.0); self.low_spin.setValue(0.5)
        self.low_spin.setSingleStep(0.1); self.low_spin.setSuffix(" Hz")
        self.high_spin = QDoubleSpinBox()
        self.high_spin.setRange(10.0, 150.0); self.high_spin.setValue(40.0)
        self.high_spin.setSuffix(" Hz")
        self.order_spin = QSpinBox()
        self.order_spin.setRange(1, 8); self.order_spin.setValue(4)
        self.btn_preprocess = QPushButton("Pretraiter")
        pre_form.addRow("Coupure basse :", self.low_spin)
        pre_form.addRow("Coupure haute :", self.high_spin)
        pre_form.addRow("Ordre du filtre :", self.order_spin)
        pre_form.addRow(self.btn_preprocess)
        layout.addWidget(pre_box)

        # --- Compression ---
        comp_box = QGroupBox("4. Compression")
        comp_form = QFormLayout(comp_box)
        self.method_combo = QComboBox()
        self.method_combo.addItems(["dwt", "zlib", "delta", "delta_zlib"])
        self.wavelet_combo = QComboBox()
        self.wavelet_combo.addItems(["db4", "db6", "sym4", "sym8", "coif3", "bior4.4"])
        self.level_spin = QSpinBox()
        self.level_spin.setRange(1, 8); self.level_spin.setValue(4)
        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["soft", "hard"])
        self.strategy_combo = QComboBox()
        self.strategy_combo.addItems(["universal", "percentile", "absolute"])
        self.threshold_spin = QDoubleSpinBox()
        self.threshold_spin.setRange(0.0, 100.0); self.threshold_spin.setValue(90.0)
        self.threshold_spin.setDecimals(4)
        self.threshold_spin.setEnabled(False)   # inutile en mode universel
        self.btn_compress = QPushButton("Compresser / Reconstruire")
        self.btn_compare = QPushButton("Comparer les 4 methodes")
        comp_form.addRow("Methode :", self.method_combo)
        comp_form.addRow("Ondelette :", self.wavelet_combo)
        comp_form.addRow("Niveau :", self.level_spin)
        comp_form.addRow("Seuillage :", self.mode_combo)
        comp_form.addRow("Strategie de seuil :", self.strategy_combo)
        comp_form.addRow("Valeur du seuil :", self.threshold_spin)
        comp_form.addRow(self.btn_compress)
        comp_form.addRow(self.btn_compare)
        layout.addWidget(comp_box)

        # --- Bonus et export ---
        extra_box = QGroupBox("5. Bonus et export")
        extra_layout = QVBoxLayout(extra_box)
        self.btn_qrs = QPushButton("Detecter les QRS")
        self.btn_adaptive = QPushButton("Compression adaptative")
        self.btn_export = QPushButton("Exporter (CSV + JSON + SQLite)")
        for b in (self.btn_qrs, self.btn_adaptive, self.btn_export):
            extra_layout.addWidget(b)
        layout.addWidget(extra_box)
        layout.addStretch()

        self._connect()
        self.set_signal_loaded(False)

    def _connect(self) -> None:
        self.btn_load.clicked.connect(self.load_requested)
        self.btn_start.clicked.connect(self.start_requested)
        self.btn_pause.clicked.connect(self.pause_requested)
        self.btn_stop.clicked.connect(self.stop_requested)
        self.btn_preprocess.clicked.connect(self.preprocess_requested)
        self.btn_compress.clicked.connect(self.compress_requested)
        self.btn_compare.clicked.connect(self.compare_requested)
        self.btn_qrs.clicked.connect(self.qrs_requested)
        self.btn_adaptive.clicked.connect(self.adaptive_requested)
        self.btn_export.clicked.connect(self.export_requested)
        self.speed_spin.valueChanged.connect(self.speed_changed)
        self.strategy_combo.currentTextChanged.connect(self._on_strategy)
        self.method_combo.currentTextChanged.connect(self._on_method)

    def _on_strategy(self, strategy: str) -> None:
        """Le champ 'seuil' n'a de sens que pour absolute et percentile."""
        self.threshold_spin.setEnabled(strategy in ("absolute", "percentile"))
        if strategy == "percentile":
            self.threshold_spin.setRange(0.0, 99.9)
            self.threshold_spin.setValue(90.0)
        elif strategy == "absolute":
            self.threshold_spin.setRange(0.0, 10.0)
            self.threshold_spin.setValue(0.05)

    def _on_method(self, method: str) -> None:
        """Les parametres d'ondelette ne concernent que la DWT."""
        is_dwt = method == "dwt"
        for w in (self.wavelet_combo, self.level_spin, self.mode_combo,
                  self.strategy_combo):
            w.setEnabled(is_dwt)
        self.threshold_spin.setEnabled(
            is_dwt and self.strategy_combo.currentText() in ("absolute", "percentile"))

    def set_signal_loaded(self, loaded: bool) -> None:
        """Empeche de compresser avant d'avoir charge un signal (cahier des charges)."""
        for b in (self.btn_start, self.btn_pause, self.btn_stop,
                  self.btn_preprocess, self.btn_compress, self.btn_compare,
                  self.btn_qrs, self.btn_adaptive, self.btn_export):
            b.setEnabled(loaded)

    def filter_params(self) -> dict:
        return {"lowcut_hz": self.low_spin.value(),
                "highcut_hz": self.high_spin.value(),
                "order": self.order_spin.value()}

    def compression_params(self) -> dict:
        method = self.method_combo.currentText()
        if method != "dwt":
            return {}
        strategy = self.strategy_combo.currentText()
        return {
            "wavelet": self.wavelet_combo.currentText(),
            "level": self.level_spin.value(),
            "threshold_mode": self.mode_combo.currentText(),
            "threshold_strategy": strategy,
            "threshold_value": (self.threshold_spin.value()
                                if strategy in ("absolute", "percentile") else None),
        }
