"""Genere les figures statiques du rapport (Matplotlib, pas de GUI)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")                    # backend sans fenetre
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from examples.synthetic_ecg import generate_ecg
from src.analysis.qrs_detection import detect_qrs
# Import des codecs : necessaire pour peupler le registre.
import src.compression.delta        # noqa: F401
import src.compression.zlib_codec   # noqa: F401
import src.compression.wavelet      # noqa: F401
from src.compression.base import get_codec
from src.preprocessing.filters import FilterParameters, frequency_response
from src.preprocessing.pipeline import preprocess

FIG = Path(__file__).resolve().parents[1] / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
RESULTS = Path(__file__).resolve().parents[1] / "results"

fs = 360.0
signal = generate_ecg(10.0, fs)
pre = preprocess(signal, fs, FilterParameters())
t = np.arange(signal.size) / fs

# --- Figure 1 : brut vs pretraite ---
fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
ax[0].plot(t, signal, lw=0.8, color="#1f77b4")
ax[0].set_title("Signal ECG brut (derive de ligne de base + bruit)")
ax[0].set_ylabel("Amplitude (mV)"); ax[0].grid(alpha=0.3)
ax[1].plot(t, pre.filtered, lw=0.8, color="#2ca02c")
ax[1].set_title("Signal pretraite — Butterworth ordre 4, 0,5–40 Hz, filtfilt")
ax[1].set_xlabel("Temps (s)"); ax[1].set_ylabel("Amplitude (mV)"); ax[1].grid(alpha=0.3)
plt.tight_layout(); plt.savefig(FIG / "fig1_pretraitement.png", dpi=140); plt.close()

# --- Figure 2 : reponse en frequence du filtre ---
w, h = frequency_response(fs, FilterParameters())
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.semilogx(w[1:], 20 * np.log10(np.maximum(h[1:], 1e-12)), color="#d62728")
ax.axvline(0.5, ls="--", c="gray"); ax.axvline(40, ls="--", c="gray")
ax.axhline(-3, ls=":", c="k", lw=0.8)
ax.set_xlim(0.05, fs / 2); ax.set_ylim(-80, 5)
ax.set_title("Reponse du filtre passe-bande (gain apres filtfilt, |H|²)")
ax.set_xlabel("Frequence (Hz)"); ax.set_ylabel("Gain (dB)"); ax.grid(alpha=0.3, which="both")
plt.tight_layout(); plt.savefig(FIG / "fig2_reponse_filtre.png", dpi=140); plt.close()

# --- Figure 3 : original vs reconstruit DWT ---
codec = get_codec("dwt")
payload = codec.compress(pre.filtered)
rec = codec.decompress(payload)
fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
ax[0].plot(t, pre.filtered, lw=0.9, label="original", color="#1f77b4")
ax[0].plot(t, rec, lw=0.9, label="reconstruit (DWT)", color="#d62728", alpha=0.8)
ax[0].legend(); ax[0].grid(alpha=0.3); ax[0].set_ylabel("Amplitude (mV)")
ax[0].set_title(f"Reconstruction DWT — db4, niveau 4, seuillage doux universel "
                f"(CR = {pre.filtered.nbytes / payload.nbytes:.2f})")
ax[1].plot(t, pre.filtered - rec, lw=0.7, color="#7f7f7f")
ax[1].set_title("Erreur de reconstruction (original − reconstruit)")
ax[1].set_xlabel("Temps (s)"); ax[1].set_ylabel("Erreur (mV)"); ax[1].grid(alpha=0.3)
plt.tight_layout(); plt.savefig(FIG / "fig3_reconstruction_dwt.png", dpi=140); plt.close()

# --- Figure 4 : compromis CR / PRD ---
sweep = pd.read_csv(RESULTS / "dwt_sweep.csv")
fig, ax1 = plt.subplots(figsize=(9, 5))
ax1.plot(sweep["CR"], sweep["PRD (%)"], "o-", color="#d62728")
for _, r in sweep.iterrows():
    ax1.annotate(f"{int(r['Coefficients supprimes (%)'])}%",
                 (r["CR"], r["PRD (%)"]), textcoords="offset points",
                 xytext=(6, 5), fontsize=8)
ax1.axhline(5, ls="--", c="green", label="seuil de qualite retenu (PRD = 5 %)")
ax1.set_xlabel("Taux de compression (CR)"); ax1.set_ylabel("PRD (%)")
ax1.set_title("Compromis compression / qualite — DWT db4 niveau 4\n"
              "(l'etiquette indique le % de coefficients supprimes)")
ax1.legend(); ax1.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(FIG / "fig4_compromis_cr_prd.png", dpi=140); plt.close()

# --- Figure 5 : comparaison des methodes ---
df_f = pd.read_csv(RESULTS / "comparison_float64.csv")
df_i = pd.read_csv(RESULTS / "comparison_int16.csv")
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
ax[0].bar(df_f["Methode"], df_f["CR"], color=["#999", "#1f77b4", "#2ca02c", "#d62728"])
ax[0].axhline(1.0, ls="--", c="k", lw=0.8)
ax[0].set_title("CR sur signal pretraite (float64)"); ax[0].set_ylabel("CR"); ax[0].grid(alpha=0.3, axis="y")
ax[1].bar(df_i["Methode"], df_i["CR"], color=["#999", "#1f77b4", "#2ca02c"])
ax[1].axhline(1.0, ls="--", c="k", lw=0.8)
ax[1].set_title("CR sur representation entiere (int16)"); ax[1].set_ylabel("CR"); ax[1].grid(alpha=0.3, axis="y")
plt.tight_layout(); plt.savefig(FIG / "fig5_comparaison_methodes.png", dpi=140); plt.close()

# --- Figure 6 : detection QRS ---
qrs = detect_qrs(pre.filtered, fs)
fig, ax = plt.subplots(figsize=(11, 4))
ax.plot(t, pre.filtered, lw=0.9, color="#2ca02c")
ax.plot(t[qrs.r_peaks], pre.filtered[qrs.r_peaks], "v", ms=9, color="#ff7f0e", label="pics R")
ax.set_title(f"Detection des complexes QRS — {qrs.r_peaks.size} pics, "
             f"frequence cardiaque estimee {qrs.heart_rate_bpm:.1f} bpm "
             f"(usage pedagogique, sans valeur diagnostique)")
ax.set_xlabel("Temps (s)"); ax.set_ylabel("Amplitude (mV)")
ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(FIG / "fig6_detection_qrs.png", dpi=140); plt.close()

for f in sorted(FIG.glob("*.png")):
    print(f"  {f.name}  ({f.stat().st_size // 1024} Ko)")
