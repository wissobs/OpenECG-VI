"""BONUS 2 : compression adaptative.

Le systeme choisit une methode et un seuil a partir de caracteristiques simples
du signal. La decision repose sur des REGLES EXPLICITES, ecrites en clair : on
peut la lire, la contester et l'expliquer a l'oral. Ce n'est volontairement pas
un "systeme intelligent" opaque.

Caracteristiques calculees :
  - variance : dispersion du signal ;
  - energie moyenne : niveau global ;
  - bruit estime : ecart-type robuste des coefficients d'ondelette de detail
    les plus fins (median(|c|)/0,6745) -- c'est l'estimateur classique ;
  - complexite : mobilite de Hjorth = ecart-type(derivee) / ecart-type(signal).
    Elle mesure a quelle vitesse le signal varie. Un ECG bruite ou tres
    arythmique a une mobilite elevee.
"""

from dataclasses import dataclass
from typing import Any, Dict

import numpy as np
import pywt

from src.utils.exceptions import EmptySignalError


@dataclass
class SignalFeatures:
    variance: float
    mean_energy: float
    noise_sigma: float
    mobility: float
    snr_estimate_db: float

    def as_dict(self) -> Dict[str, float]:
        return {k: round(float(v), 6) for k, v in self.__dict__.items()}


def extract_features(signal: np.ndarray, wavelet: str = "db4") -> SignalFeatures:
    x = np.asarray(signal, dtype=np.float64).ravel()
    if x.size < 16:
        raise EmptySignalError("Signal trop court pour extraire des caracteristiques.")

    variance = float(np.var(x))
    mean_energy = float(np.mean(x ** 2))

    detail = pywt.wavedec(x, wavelet, level=1)[-1]
    noise_sigma = float(np.median(np.abs(detail)) / 0.6745) if detail.size else 0.0

    dx = np.diff(x)
    mobility = float(np.std(dx) / np.std(x)) if np.std(x) > 0 else 0.0

    snr = (10.0 * np.log10(mean_energy / (noise_sigma ** 2))
           if noise_sigma > 0 and mean_energy > 0 else float("inf"))

    return SignalFeatures(variance, mean_energy, noise_sigma, mobility, float(snr))


def recommend(signal: np.ndarray, require_lossless: bool = False,
              wavelet: str = "db4") -> Dict[str, Any]:
    """Recommande une methode et des parametres, avec la justification."""
    f = extract_features(signal, wavelet)

    if require_lossless:
        return {
            "method": "delta_zlib",
            "params": {"level": 9},
            "features": f.as_dict(),
            "rationale": (
                "Reconstruction exacte exigee : seules les methodes sans perte "
                "sont eligibles. Delta+zlib est retenu car la decorrelation "
                "prealable reduit l'entropie et ameliore le codage entropique."
            ),
        }

    # Regle 1 : signal tres bruite (SNR faible) -> le seuillage par ondelettes
    # supprime beaucoup de coefficients de bruit : on peut etre agressif.
    if f.snr_estimate_db < 15.0:
        return {
            "method": "dwt",
            "params": {"wavelet": wavelet, "level": 5, "threshold_mode": "soft",
                       "threshold_strategy": "universal"},
            "features": f.as_dict(),
            "rationale": (
                f"SNR estime faible ({f.snr_estimate_db:.1f} dB) : une grande part "
                f"des coefficients de detail code du bruit. Un seuillage doux "
                f"universel au niveau 5 les elimine et compresse fortement sans "
                f"detruire l'information utile."
            ),
        }

    # Regle 2 : signal tres regulier (mobilite faible) -> peu de contenu haute
    # frequence, la DWT concentre l'energie sur tres peu de coefficients.
    if f.mobility < 0.10:
        return {
            "method": "dwt",
            "params": {"wavelet": wavelet, "level": 4, "threshold_mode": "soft",
                       "threshold_strategy": "percentile", "threshold_value": 90.0},
            "features": f.as_dict(),
            "rationale": (
                f"Mobilite faible ({f.mobility:.3f}) : le signal varie lentement, "
                f"son energie se concentre sur peu de coefficients. Conserver les "
                f"10 % de coefficients les plus energetiques suffit."
            ),
        }

    # Regle 3 : signal propre et riche -> la perte est risquee, on privilegie
    # une methode sans perte.
    if f.snr_estimate_db > 30.0:
        return {
            "method": "delta_zlib",
            "params": {"level": 9},
            "features": f.as_dict(),
            "rationale": (
                f"SNR estime eleve ({f.snr_estimate_db:.1f} dB) : le signal est propre, "
                f"les details fins sont probablement de l'information et non du bruit. "
                f"On preserve l'exactitude avec une methode sans perte."
            ),
        }

    # Regle 4 : cas intermediaire -> compromis par defaut.
    return {
        "method": "dwt",
        "params": {"wavelet": wavelet, "level": 4, "threshold_mode": "soft",
                   "threshold_strategy": "universal"},
        "features": f.as_dict(),
        "rationale": (
            f"Cas intermediaire (SNR {f.snr_estimate_db:.1f} dB, mobilite {f.mobility:.3f}) : "
            f"configuration par defaut db4 niveau 4, seuil universel doux, qui offre "
            f"generalement un bon compromis compression / fidelite sur l'ECG."
        ),
    }
