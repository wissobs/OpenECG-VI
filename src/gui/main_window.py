"""Fenetre principale : orchestre les modules metier.

Separation stricte : cette classe ne contient AUCUN calcul de traitement du
signal. Elle appelle les modules de `src/` et affiche les resultats. C'est ce
qui permet de tester toute la logique sans lancer Qt.

Gestion des erreurs : toutes les operations metier passent par `_guard`, qui
attrape `OpenEcgError` et affiche un message comprehensible plutot qu'une
trace Python.
"""

from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (QApplication, QHBoxLayout, QMainWindow,
                             QMessageBox, QScrollArea, QSplitter, QStatusBar,
                             QWidget)

from src.acquisition.record_loader import EcgRecord, RecordLoader
from src.acquisition.simulator import AcquisitionEngine, build_qt_simulator
from src.analysis.adaptive import recommend
from src.analysis.qrs_detection import compare_with_annotations, detect_qrs
from src.compression.base import get_codec
from src.evaluation.comparator import Comparator, run_method
from src.gui.control_panel import ControlPanel
from src.gui.metrics_panel import MetricsPanel
from src.gui.plot_panel import PlotPanel
from src.preprocessing.filters import FilterParameters
from src.preprocessing.pipeline import preprocess
from src.storage.experiment_db import ExperimentDB
from src.storage.exporters import (export_dataframe_csv, export_json,
                                   export_signals_csv)
from src.utils.config import Config
from src.utils.exceptions import OpenEcgError
from src.utils.logging_setup import get_logger

logger = get_logger(__name__)


class MainWindow(QMainWindow):
    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        self.loader = RecordLoader(config.dir("data", "raw_dir"))
        self.db = ExperimentDB(config.path("database", "sqlite_path"))

        # Etat de l'application
        self.record: Optional[EcgRecord] = None
        self.filtered: Optional[np.ndarray] = None
        self.reconstructed: Optional[np.ndarray] = None
        self.last_metrics: Optional[dict] = None
        self.last_method: Optional[str] = None
        self.last_params: dict = {}
        self.comparison_df = None
        self.conclusion: dict = {}
        self.simulator = None

        self.setWindowTitle("OpenECG-VI — Instrument virtuel de compression ECG")
        self.resize(1500, 900)
        self._build_ui()
        self._connect()
        self.status(
            "Pret. Choisissez un enregistrement MIT-BIH puis cliquez sur « Charger »."
        )

    # ---------- Construction de l'interface ----------

    def _build_ui(self) -> None:
        self.controls = ControlPanel()
        self.plots = PlotPanel()
        self.metrics = MetricsPanel()

        left = QScrollArea()
        left.setWidget(self.controls)
        left.setWidgetResizable(True)
        left.setMinimumWidth(340)
        left.setMaximumWidth(400)

        right = QScrollArea()
        right.setWidget(self.metrics)
        right.setWidgetResizable(True)
        right.setMinimumWidth(420)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(left)
        splitter.addWidget(self.plots)
        splitter.addWidget(right)
        splitter.setStretchFactor(1, 1)

        container = QWidget()
        layout = QHBoxLayout(container)
        layout.addWidget(splitter)
        self.setCentralWidget(container)
        self.setStatusBar(QStatusBar())

    def _connect(self) -> None:
        c = self.controls
        c.load_requested.connect(self.on_load)
        c.start_requested.connect(self.on_start)
        c.pause_requested.connect(self.on_pause)
        c.stop_requested.connect(self.on_stop)
        c.preprocess_requested.connect(self.on_preprocess)
        c.compress_requested.connect(self.on_compress)
        c.compare_requested.connect(self.on_compare)
        c.qrs_requested.connect(self.on_qrs)
        c.adaptive_requested.connect(self.on_adaptive)
        c.export_requested.connect(self.on_export)
        c.speed_changed.connect(self.on_speed)

    # ---------- Utilitaires ----------

    def status(self, message: str) -> None:
        self.statusBar().showMessage(message)
        logger.info(message)

    def _guard(self, action: Callable, context: str) -> None:
        """Enveloppe toute action metier : traduit les erreurs en messages clairs."""
        try:
            action()
        except OpenEcgError as exc:
            # Erreur metier prevue : message lisible, pas de trace.
            QMessageBox.warning(self, context, str(exc))
            self.status(f"{context} : {exc}")
        except Exception as exc:  # garde-fou : rien ne doit faire planter la GUI
            logger.exception("Erreur inattendue pendant : %s", context)
            QMessageBox.critical(
                self, context,
                f"Une erreur inattendue est survenue.\n\n{type(exc).__name__} : {exc}"
            )
            self.status(f"{context} : erreur inattendue.")

    def _require_signal(self) -> np.ndarray:
        if self.record is None:
            raise OpenEcgError("Aucun signal charge. Cliquez d'abord sur « Charger ».")
        return self.record.signal

    def _signal_to_compress(self) -> np.ndarray:
        """Le signal pretraite si disponible, sinon le signal brut.

        On compresse en unites physiques (mV), jamais le signal normalise :
        la normalisation changerait l'echelle et rendrait le PRD incomparable.
        """
        self._require_signal()
        if self.filtered is None:
            raise OpenEcgError(
                "Signal non pretraite. Cliquez sur « Pretraiter » avant de compresser."
            )
        return self.filtered

    def _time_axis(self) -> np.ndarray:
        return np.arange(self.record.n_samples) / self.record.fs

    # ---------- Actions ----------

    def on_load(self) -> None:
        def action():
            name = self.controls.record_combo.currentText().strip()
            channel = self.controls.channel_spin.value()
            self.status(f"Chargement de l'enregistrement {name}...")
            QApplication.processEvents()

            record = self.loader.load(name, channel)
            self.record = record.segment(self.controls.segment_spin.value())

            self.filtered = None
            self.reconstructed = None
            self.last_metrics = None
            self.metrics.reset()
            self.plots.clear_all()

            info = self.record.describe()
            self.metrics.set_record_info(info)
            self.plots.show_original(self._time_axis(), self.record.signal)

            engine = AcquisitionEngine(
                self.record.signal, self.record.fs,
                buffer_seconds=self.config.get("acquisition", "buffer_seconds"),
                speed_factor=self.controls.speed_spin.value(),
            )
            Simulator = build_qt_simulator()
            self.simulator = Simulator(
                engine, interval_ms=self.config.get("acquisition", "timer_interval_ms"))
            self.simulator.buffer_updated.connect(self.plots.update_realtime)
            self.simulator.finished.connect(
                lambda: self.status("Acquisition simulee terminee."))

            self.controls.set_signal_loaded(True)
            self.status(
                f"{name} charge : {info['n_samples']} echantillons, "
                f"{info['fs_hz']:.0f} Hz, {info['duration_s']:.1f} s, "
                f"{info['n_annotations']} annotations."
            )
        self._guard(action, "Chargement")

    def on_start(self) -> None:
        def action():
            self._require_signal()
            self.simulator.start()
            self.status("Acquisition simulee en cours...")
        self._guard(action, "Acquisition")

    def on_pause(self) -> None:
        def action():
            engine = self.simulator.engine
            if engine.state.value == "running":
                self.simulator.pause()
                self.status("Acquisition en pause.")
            else:
                self.simulator.resume()
                self.status("Acquisition reprise.")
        self._guard(action, "Acquisition")

    def on_stop(self) -> None:
        def action():
            self.simulator.stop()
            self.plots.show_original(self._time_axis(), self.record.signal)
            self.status("Acquisition arretee.")
        self._guard(action, "Acquisition")

    def on_speed(self, factor: float) -> None:
        if self.simulator is not None:
            self.simulator.set_speed(factor)

    def on_preprocess(self) -> None:
        def action():
            signal = self._require_signal()
            params = FilterParameters(**self.controls.filter_params())
            result = preprocess(signal, self.record.fs, params)
            self.filtered = result.filtered
            self.plots.show_filtered(self._time_axis(), self.filtered)
            self.status(
                f"Pretraitement applique : Butterworth ordre {params.order}, "
                f"{params.lowcut_hz}–{params.highcut_hz} Hz, filtrage aller-retour "
                f"(phase preservee)."
            )
        self._guard(action, "Pretraitement")

    def on_compress(self) -> None:
        def action():
            signal = self._signal_to_compress()
            method = self.controls.method_combo.currentText()
            params = self.controls.compression_params()

            run = run_method(signal, method, repeats=5, **params)
            self.reconstructed = run.reconstructed
            self.last_metrics = run.metrics.as_dict()
            self.last_method = method
            self.last_params = params

            self.metrics.set_metrics(self.last_metrics)
            self.plots.show_reconstructed(self._time_axis(), signal, self.reconstructed)

            m = run.metrics
            self.status(
                f"{method} : CR = {m.compression_ratio:.2f}, "
                f"PRD = {m.prd_percent:.3f} %, RMSE = {m.rmse:.5f} mV "
                f"({m.original_bytes} o -> {m.compressed_bytes} o)."
            )
        self._guard(action, "Compression")

    def on_compare(self) -> None:
        def action():
            signal = self._signal_to_compress()
            self.status("Comparaison des 4 methodes en cours...")
            QApplication.processEvents()

            comparator = Comparator(repeats=5)
            params = {"dwt": self.controls.compression_params()}
            runs = comparator.run(signal, method_params=params)

            self.comparison_df = comparator.to_dataframe()
            self.conclusion = comparator.conclude()
            self.metrics.set_comparison(self.comparison_df, self.conclusion)

            # On affiche la reconstruction de la methode selectionnee.
            method = self.controls.method_combo.currentText()
            self.reconstructed = runs[method].reconstructed
            self.last_metrics = runs[method].metrics.as_dict()
            self.last_method = method
            self.metrics.set_metrics(self.last_metrics)
            self.plots.show_reconstructed(self._time_axis(), signal, self.reconstructed)

            self.status(
                f"Comparaison terminee. Meilleure reduction : "
                f"{self.conclusion['meilleure_reduction']} "
                f"(CR = {self.conclusion['meilleure_reduction_cr']})."
            )
        self._guard(action, "Comparaison")

    def on_qrs(self) -> None:
        def action():
            signal = self.filtered if self.filtered is not None else self._require_signal()
            result = detect_qrs(signal, self.record.fs)
            t = self._time_axis()

            if result.r_peaks.size:
                self.plots.show_r_peaks(t[result.r_peaks], signal[result.r_peaks])

            message = (f"{result.r_peaks.size} complexes QRS detectes. "
                       f"Frequence cardiaque estimee : "
                       f"{result.heart_rate_bpm:.1f} bpm."
                       if result.heart_rate_bpm else
                       f"{result.r_peaks.size} complexes QRS detectes.")

            if self.record.annotation_samples.size:
                scores = compare_with_annotations(
                    result.r_peaks, self.record.annotation_samples, self.record.fs)
                message += (f" Comparaison aux annotations MIT-BIH : "
                            f"sensibilite {scores['sensitivity']:.3f}, "
                            f"precision {scores['precision']:.3f}, "
                            f"F1 {scores['f1_score']:.3f}.")
            self.status(message)
            QMessageBox.information(
                self, "Detection QRS",
                message + "\n\nCette detection est pedagogique et n'a aucune "
                          "valeur diagnostique."
            )
        self._guard(action, "Detection QRS")

    def on_adaptive(self) -> None:
        def action():
            signal = self._signal_to_compress()
            reco = recommend(signal)
            QMessageBox.information(
                self, "Compression adaptative",
                f"Methode recommandee : {reco['method']}\n\n"
                f"Justification :\n{reco['rationale']}\n\n"
                f"Caracteristiques mesurees :\n"
                + "\n".join(f"  {k} = {v}" for k, v in reco["features"].items())
            )
            self.controls.method_combo.setCurrentText(reco["method"])
            self.status(f"Compression adaptative : '{reco['method']}' recommandee.")
        self._guard(action, "Compression adaptative")

    def on_export(self) -> None:
        def action():
            self._require_signal()
            if self.last_metrics is None:
                raise OpenEcgError(
                    "Rien a exporter : lancez d'abord une compression."
                )
            out = self.config.dir("data", "exported_dir")
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            base = f"{self.record.record_name}_{self.last_method}_{stamp}"

            csv_path = export_signals_csv(
                out / f"{base}_signaux.csv", self.record.fs,
                self.record.signal, self.filtered, self.reconstructed)

            files = {"signaux_csv": str(csv_path)}
            if self.comparison_df is not None:
                cmp_path = export_dataframe_csv(
                    out / f"{base}_comparaison.csv", self.comparison_df)
                files["comparaison_csv"] = str(cmp_path)

            payload = {
                "enregistrement": self.record.describe(),
                "pretraitement": self.controls.filter_params(),
                "methode": self.last_method,
                "parametres_compression": self.last_params,
                "metriques": self.last_metrics,
                "conclusion": self.conclusion,
                "avertissement": ("Application pedagogique. Aucune valeur "
                                  "diagnostique ni certification medicale."),
            }
            json_path = export_json(out / f"{base}_resultats.json", payload)
            files["resultats_json"] = str(json_path)

            exp_id = self.db.save(
                record_info=self.record.describe(),
                preprocessing=self.controls.filter_params(),
                method=self.last_method,
                method_params=self.last_params,
                metrics=self.last_metrics,
                files=files,
            )
            self.status(f"Export termine. Experience {exp_id} sauvegardee dans {out}.")
            QMessageBox.information(
                self, "Export",
                f"Experience {exp_id} sauvegardee.\n\n"
                + "\n".join(f"- {Path(p).name}" for p in files.values())
            )
        self._guard(action, "Export")
