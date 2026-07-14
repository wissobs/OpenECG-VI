"""Protocole experimental complet.

Produit dans `results/` :
  - comparison_float64.csv  : compression du signal pretraite (float64, mV)
  - comparison_int16.csv    : compression de la representation entiere
  - dwt_sweep.csv           : influence du seuil DWT (courbe CR / PRD)
  - benchmark_summary.json  : conclusions et conditions experimentales

"""

import json
import platform
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from examples.synthetic_ecg import generate_ecg
from src.acquisition.record_loader import RecordLoader
from src.analysis.qrs_detection import detect_qrs
from src.evaluation.comparator import Comparator, run_method
from src.preprocessing.filters import FilterParameters
from src.preprocessing.pipeline import preprocess
from src.utils.config import Config
from src.utils.exceptions import OpenEcgError

RESULTS = Path(__file__).resolve().parents[1] / "results"
RESULTS.mkdir(exist_ok=True)

SEGMENT_S = 10.0
REPEATS = 10          # moyenne sur 10 executions : une mesure unique est bruitee


def load_signal(record_name: str = "100"):
    """Charge MIT-BIH si possible, sinon bascule sur du synthetique EN LE DISANT."""
    config = Config.load("config/default.json")
    loader = RecordLoader(config.dir("data", "raw_dir"))
    try:
        rec = loader.load(record_name, 0).segment(SEGMENT_S)
        return rec.signal, rec.raw_signal, rec.fs, f"MIT-BIH {record_name}", True
    except OpenEcgError as exc:
        print(f"[!] MIT-BIH indisponible ({type(exc).__name__}).")
        print("[!] Utilisation d'un ECG SYNTHETIQUE : les resultats sont etiquetes "
              "comme tels et ne doivent pas etre presentes comme reels.\n")
        fs = 360.0
        s = generate_ecg(SEGMENT_S, fs)
        raw = np.round(s * 200).astype(np.int16)   # emule un convertisseur
        return s, raw, fs, "SYNTHETIQUE (MIT-BIH indisponible)", False


def main() -> int:
    signal, raw, fs, source, is_real = load_signal()
    print(f"Source : {source} | {signal.size} echantillons | fs = {fs:.0f} Hz\n")

    pre = preprocess(signal, fs, FilterParameters())
    filtered = pre.filtered

    # --- Experience 1 : signal pretraite, float64 (unites physiques, mV) ---
    print("=== Experience 1 : signal pretraite (float64, mV) ===")
    comp_f = Comparator(repeats=REPEATS)
    comp_f.run(filtered)
    df_float = comp_f.to_dataframe()
    df_float.to_csv(RESULTS / "comparison_float64.csv", index=False)
    print(df_float.to_string(index=False), "\n")

    # --- Experience 2 : representation entiere du convertisseur (int16) ---
    print("=== Experience 2 : representation entiere (int16, unites ADC) ===")
    comp_i = Comparator(repeats=REPEATS)
    comp_i.run(raw, methods=["delta", "delta_zlib", "zlib"])
    df_int = comp_i.to_dataframe()
    df_int.to_csv(RESULTS / "comparison_int16.csv", index=False)
    print(df_int.to_string(index=False), "\n")

    # --- Experience 3 : influence du seuil DWT (compromis CR / PRD) ---
    print("=== Experience 3 : balayage du seuil DWT ===")
    rows = []
    for pct in [50, 70, 80, 90, 95, 97, 99]:
        run = run_method(filtered, "dwt", repeats=3, wavelet="db4", level=4,
                         threshold_mode="soft", threshold_strategy="percentile",
                         threshold_value=float(pct))
        m = run.metrics
        rows.append({
            "Coefficients supprimes (%)": pct,
            "Coefficients conserves": run.payload_meta["n_coefficients_kept"],
            "CR": round(m.compression_ratio, 3),
            "PRD (%)": round(m.prd_percent, 4),
            "RMSE (mV)": round(m.rmse, 6),
        })
    df_sweep = pd.DataFrame(rows)
    df_sweep.to_csv(RESULTS / "dwt_sweep.csv", index=False)
    print(df_sweep.to_string(index=False), "\n")

    # --- Synthese ---
    qrs = detect_qrs(filtered, fs)
    summary = {
        "date": datetime.now().isoformat(timespec="seconds"),
        "source_donnees": source,
        "donnees_reelles_mitbih": is_real,
        "avertissement": (
            "Resultats obtenus sur des donnees SYNTHETIQUES. Ne pas les presenter "
            "comme des mesures MIT-BIH." if not is_real else
            "Resultats obtenus sur des donnees MIT-BIH reelles."
        ),
        "conditions": {
            "segment_s": SEGMENT_S,
            "fs_hz": fs,
            "n_samples": int(signal.size),
            "repetitions_chronometrage": REPEATS,
            "pretraitement": FilterParameters().as_dict(),
            "python": platform.python_version(),
            "plateforme": platform.platform(),
        },
        "conclusion_float64": comp_f.conclude(),
        "conclusion_int16": comp_i.conclude(),
        "qrs": qrs.as_dict(),
    }
    (RESULTS / "benchmark_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    print("Conclusion (float64) :", comp_f.conclude()["commentaire"][:110], "...")
    print(f"\nFichiers ecrits dans {RESULTS}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
