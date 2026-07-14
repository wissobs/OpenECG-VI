"""Panneau d'affichage des metriques et du tableau comparatif."""

from typing import Dict, List

import pandas as pd
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (QFormLayout, QGroupBox, QHeaderView, QLabel,
                             QTableWidget, QTableWidgetItem, QTextEdit,
                             QVBoxLayout, QWidget)


class MetricsPanel(QWidget):
    FIELDS: List[tuple[str, str]] = [
        ("record", "Enregistrement"),
        ("fs", "Frequence d'echantillonnage"),
        ("duration", "Duree"),
        ("n_samples", "Nombre d'echantillons"),
        ("method", "Methode de compression"),
        ("original_bytes", "Taille originale"),
        ("compressed_bytes", "Taille compressee"),
        ("cr", "Taux de compression (CR)"),
        ("reduction", "Reduction"),
        ("rmse", "RMSE"),
        ("prd", "PRD"),
        ("comp_ms", "Temps de compression"),
        ("decomp_ms", "Temps de decompression"),
        ("lossless", "Reconstruction"),
    ]

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)

        box = QGroupBox("Informations et metriques")
        form = QFormLayout(box)
        self.labels: Dict[str, QLabel] = {}
        mono = QFont("Monospace")
        mono.setStyleHint(QFont.StyleHint.TypeWriter)
        for key, caption in self.FIELDS:
            lbl = QLabel("—")
            lbl.setFont(mono)
            lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            self.labels[key] = lbl
            form.addRow(f"{caption} :", lbl)
        layout.addWidget(box)

        comp_box = QGroupBox("Comparaison des methodes")
        comp_layout = QVBoxLayout(comp_box)
        self.table = QTableWidget(0, 0)
        self.table.setAlternatingRowColors(True)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setMinimumHeight(150)
        comp_layout.addWidget(self.table)

        self.conclusion = QTextEdit()
        self.conclusion.setReadOnly(True)
        self.conclusion.setMaximumHeight(120)
        self.conclusion.setPlaceholderText(
            "La conclusion apparaitra apres avoir lance la comparaison."
        )
        comp_layout.addWidget(self.conclusion)
        layout.addWidget(comp_box)

    def set_record_info(self, info: dict) -> None:
        self.labels["record"].setText(
            f"{info['record_name']} (canal {info['channel']} — {info['channel_name']})")
        self.labels["fs"].setText(f"{info['fs_hz']:.1f} Hz")
        self.labels["duration"].setText(f"{info['duration_s']:.2f} s")
        self.labels["n_samples"].setText(f"{info['n_samples']}")

    def set_metrics(self, m: dict) -> None:
        self.labels["method"].setText(str(m["method"]))
        self.labels["original_bytes"].setText(f"{m['original_bytes']} o")
        self.labels["compressed_bytes"].setText(f"{m['compressed_bytes']} o")
        self.labels["cr"].setText(f"{m['compression_ratio']:.3f}")
        self.labels["reduction"].setText(f"{m['reduction_percent']:.2f} %")
        self.labels["rmse"].setText(f"{m['rmse']:.6f} mV")
        self.labels["prd"].setText(f"{m['prd_percent']:.4f} %")
        self.labels["comp_ms"].setText(f"{m['compression_ms']:.3f} ms")
        self.labels["decomp_ms"].setText(f"{m['decompression_ms']:.3f} ms")
        if m["exact_reconstruction"]:
            self.labels["lossless"].setText("exacte (bit a bit)")
        elif m.get("numerically_exact"):
            self.labels["lossless"].setText("exacte (a l'arrondi machine pres)")
        else:
            self.labels["lossless"].setText("avec perte")

    def set_comparison(self, df: pd.DataFrame, conclusion: dict) -> None:
        self.table.setRowCount(len(df))
        self.table.setColumnCount(len(df.columns))
        self.table.setHorizontalHeaderLabels([str(c) for c in df.columns])
        for i, (_, row) in enumerate(df.iterrows()):
            for j, value in enumerate(row):
                self.table.setItem(i, j, QTableWidgetItem(str(value)))
        self.table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents)

        if conclusion:
            self.conclusion.setPlainText(
                f"Meilleure reduction  : {conclusion['meilleure_reduction']} "
                f"(CR = {conclusion['meilleure_reduction_cr']})\n"
                f"Meilleure fidelite   : {conclusion['meilleure_fidelite']} "
                f"(PRD = {conclusion['meilleure_fidelite_prd']} %)\n"
                f"Methode la plus rapide : {conclusion['plus_rapide']}\n"
                f"Meilleur compromis   : {conclusion['meilleur_compromis']}\n\n"
                f"{conclusion['commentaire']}"
            )

    def reset(self) -> None:
        for lbl in self.labels.values():
            lbl.setText("—")
        self.table.setRowCount(0)
        self.conclusion.clear()
