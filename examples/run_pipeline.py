"""Chaine complete en ligne de commande, sans interface graphique.

    python examples/run_pipeline.py --record 100 --seconds 10

Sert a verifier que toute la logique metier fonctionne independamment de Qt.
Si MIT-BIH est inaccessible, bascule sur un ECG synthetique et le SIGNALE.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from examples.synthetic_ecg import generate_ecg
from src.acquisition.record_loader import RecordLoader
from src.analysis.qrs_detection import compare_with_annotations, detect_qrs
from src.evaluation.comparator import Comparator
from src.preprocessing.filters import FilterParameters
from src.preprocessing.pipeline import preprocess
from src.utils.config import Config
from src.utils.exceptions import OpenEcgError


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", default="100")
    parser.add_argument("--channel", type=int, default=0)
    parser.add_argument("--seconds", type=float, default=10.0)
    args = parser.parse_args()

    config = Config.load("config/default.json")
    loader = RecordLoader(config.dir("data", "raw_dir"))

    annotations = None
    try:
        record = loader.load(args.record, args.channel).segment(args.seconds)
        signal, fs = record.signal, record.fs
        annotations = record.annotation_samples
        source = f"MIT-BIH reel (enregistrement {args.record})"
    except OpenEcgError as exc:
        print(f"[!] MIT-BIH inaccessible : {exc}")
        print("[!] Bascule sur un ECG SYNTHETIQUE. "
              "Les resultats ci-dessous ne portent PAS sur des donnees reelles.\n")
        fs = 360.0
        signal = generate_ecg(args.seconds, fs)
        source = "ECG SYNTHETIQUE (MIT-BIH indisponible)"

    print(f"Source          : {source}")
    print(f"Echantillons    : {signal.size}   fs = {fs:.0f} Hz   "
          f"duree = {signal.size / fs:.1f} s\n")

    result = preprocess(signal, fs, FilterParameters())
    print("Pretraitement   : Butterworth ordre 4, 0,5-40 Hz, filtfilt (phase preservee)\n")

    comparator = Comparator(repeats=5)
    comparator.run(result.filtered)
    print(comparator.to_dataframe().to_string(index=False))
    print()

    conclusion = comparator.conclude()
    print(f"Meilleure reduction : {conclusion['meilleure_reduction']} "
          f"(CR = {conclusion['meilleure_reduction_cr']})")
    print(f"Meilleure fidelite  : {conclusion['meilleure_fidelite']} "
          f"(PRD = {conclusion['meilleure_fidelite_prd']} %)")
    print(f"Plus rapide         : {conclusion['plus_rapide']}")
    print(f"Meilleur compromis  : {conclusion['meilleur_compromis']}")
    print(f"\n{conclusion['commentaire']}\n")

    qrs = detect_qrs(result.filtered, fs)
    print(f"QRS detectes : {qrs.r_peaks.size}   "
          f"frequence cardiaque estimee : "
          f"{qrs.heart_rate_bpm:.1f} bpm" if qrs.heart_rate_bpm else "")
    if annotations is not None and annotations.size:
        scores = compare_with_annotations(qrs.r_peaks, annotations, fs)
        print(f"Comparaison aux annotations MIT-BIH : {scores}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
