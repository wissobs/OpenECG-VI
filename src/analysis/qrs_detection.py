"""BONUS 1 : detection des complexes QRS et estimation de la frequence cardiaque.

AVERTISSEMENT : cette detection est pedagogique. Elle n'est ni validee
cliniquement, ni certifiee comme dispositif medical. Elle ne doit servir a
aucun diagnostic.

Methode, inspiree de Pan-Tompkins mais volontairement simplifiee pour rester
explicable a l'oral :

  1. passe-bande (deja fait par le pretraitement) ;
  2. derivation : le QRS a la pente la plus raide du signal, la derivee
     l'amplifie donc par rapport aux ondes P et T, plus lentes ;
  3. elevation au carre : rend tout positif et accentue les grandes valeurs ;
  4. integration sur fenetre glissante (~150 ms, la largeur d'un QRS) : lisse
     et transforme le complexe en une bosse unique ;
  5. `scipy.signal.find_peaks` avec une distance minimale de 200 ms, qui
     correspond a la periode refractaire physiologique du coeur (on ne peut pas
     avoir deux battements a moins de 200 ms d'intervalle, soit 300 bpm).
"""

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
from scipy import signal as sps

from src.utils.exceptions import EmptySignalError


@dataclass
class QrsResult:
    r_peaks: np.ndarray          # indices des pics R
    heart_rate_bpm: Optional[float]
    rr_intervals_s: np.ndarray

    def as_dict(self) -> Dict:
        return {
            "n_r_peaks": int(self.r_peaks.size),
            "heart_rate_bpm": (round(self.heart_rate_bpm, 2)
                               if self.heart_rate_bpm is not None else None),
            "mean_rr_s": (round(float(self.rr_intervals_s.mean()), 4)
                          if self.rr_intervals_s.size else None),
        }


def detect_qrs(signal: np.ndarray, fs: float,
               integration_ms: float = 150.0,
               refractory_ms: float = 200.0) -> QrsResult:
    x = np.asarray(signal, dtype=np.float64).ravel()
    if x.size < int(fs):
        raise EmptySignalError("Signal trop court pour detecter des complexes QRS (< 1 s).")

    derivative = np.diff(x, prepend=x[0])
    squared = derivative ** 2
    window = max(1, int(integration_ms * fs / 1000.0))
    integrated = np.convolve(squared, np.ones(window) / window, mode="same")

    # Seuil adaptatif simple : la moyenne du signal integre plus un demi
    # ecart-type. Regle explicable, pas une boite noire.
    threshold = integrated.mean() + 0.5 * integrated.std()
    distance = max(1, int(refractory_ms * fs / 1000.0))
    peaks, _ = sps.find_peaks(integrated, height=threshold, distance=distance)

    # L'integration decale legerement le maximum : on recale chaque pic sur le
    # vrai maximum local du signal filtre, dans une fenetre de +/- 50 ms.
    half = max(1, int(0.05 * fs))
    refined = []
    for p in peaks:
        lo, hi = max(0, p - half), min(x.size, p + half + 1)
        refined.append(lo + int(np.argmax(np.abs(x[lo:hi]))))
    r_peaks = np.unique(np.array(refined, dtype=np.int64)) if refined else np.array([], dtype=np.int64)

    rr = np.diff(r_peaks) / fs if r_peaks.size > 1 else np.array([])
    hr = float(60.0 / rr.mean()) if rr.size else None
    return QrsResult(r_peaks=r_peaks, heart_rate_bpm=hr, rr_intervals_s=rr)


def compare_with_annotations(detected: np.ndarray, reference: np.ndarray,
                             fs: float, tolerance_ms: float = 150.0) -> Dict[str, float]:
    """Compare les pics detectes aux annotations MIT-BIH.

    Un pic detecte est un vrai positif s'il tombe a moins de `tolerance_ms`
    d'une annotation de reference. La tolerance est necessaire : les annotations
    MIT-BIH sont placees par des cardiologues sur le pic R, mais notre detecteur
    peut le situer quelques echantillons plus loin.

    Sensibilite = VP / (VP + FN)  : proportion de battements reels retrouves
    Precision   = VP / (VP + FP)  : proportion de detections qui sont correctes
    F1          = moyenne harmonique des deux
    """
    tol = tolerance_ms * fs / 1000.0
    detected = np.asarray(detected, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)

    if reference.size == 0:
        return {"true_positives": 0, "false_positives": int(detected.size),
                "false_negatives": 0, "sensitivity": float("nan"),
                "precision": float("nan"), "f1_score": float("nan")}

    matched_ref = set()
    tp = 0
    for d in detected:
        distances = np.abs(reference - d)
        j = int(np.argmin(distances))
        if distances[j] <= tol and j not in matched_ref:
            matched_ref.add(j)
            tp += 1
    fp = int(detected.size) - tp
    fn = int(reference.size) - tp

    sensitivity = tp / (tp + fn) if (tp + fn) else float("nan")
    precision = tp / (tp + fp) if (tp + fp) else float("nan")
    f1 = (2 * sensitivity * precision / (sensitivity + precision)
          if sensitivity + precision > 0 else float("nan"))

    return {
        "true_positives": tp, "false_positives": fp, "false_negatives": fn,
        "sensitivity": round(float(sensitivity), 4),
        "precision": round(float(precision), 4),
        "f1_score": round(float(f1), 4),
    }
