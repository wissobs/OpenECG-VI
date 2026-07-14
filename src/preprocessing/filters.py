"""Filtrage du signal ECG.

Filtre passe-bande Butterworth 0,5 - 40 Hz :
  - la borne basse (0,5 Hz) attenue la derive de la ligne de base, causee par
    la respiration et les mouvements des electrodes ;
  - la borne haute (40 Hz) reduit le bruit haute frequence (EMG musculaire,
    50 Hz du secteur en Europe).
Cette bande conserve les ondes P, les complexes QRS et les ondes T, qui portent
l'information diagnostique.

Deux choix a justifier :
  - Butterworth : reponse la plus plate possible dans la bande passante, donc
    pas d'ondulation qui deformerait l'amplitude des pics R.
  - filtfilt (filtrage aller-retour) : un filtre RII introduit un dephasage qui
    decale les pics dans le temps. filtfilt filtre une fois dans chaque sens :
    les dephasages s'annulent exactement. Contrepartie : l'ordre effectif est
    double, et le filtre n'est pas causal (il ne peut donc pas s'appliquer en
    temps reel echantillon par echantillon).
  - format SOS (second-order sections) plutot que (b, a) : numeriquement stable
    aux ordres eleves, la ou (b, a) diverge.
"""

from dataclasses import dataclass, asdict
from typing import Dict

import numpy as np
from scipy import signal as sps

from src.utils.exceptions import EmptySignalError, InvalidFilterParameterError


@dataclass
class FilterParameters:
    lowcut_hz: float = 0.5
    highcut_hz: float = 40.0
    order: int = 4
    normalization: str = "zscore"

    def as_dict(self) -> Dict:
        return asdict(self)


def validate_filter(fs: float, params: FilterParameters, n_samples: int) -> None:
    """Verifie la coherence des parametres avant tout calcul."""
    nyquist = fs / 2.0
    if fs <= 0:
        raise InvalidFilterParameterError("La frequence d'echantillonnage doit etre positive.")
    if params.lowcut_hz <= 0:
        raise InvalidFilterParameterError("La frequence basse doit etre strictement positive.")
    if params.highcut_hz <= params.lowcut_hz:
        raise InvalidFilterParameterError(
            f"La frequence haute ({params.highcut_hz} Hz) doit etre superieure "
            f"a la frequence basse ({params.lowcut_hz} Hz)."
        )
    if params.highcut_hz >= nyquist:
        raise InvalidFilterParameterError(
            f"La frequence haute ({params.highcut_hz} Hz) doit rester sous la "
            f"frequence de Nyquist ({nyquist} Hz)."
        )
    if params.order < 1:
        raise InvalidFilterParameterError("L'ordre du filtre doit valoir au moins 1.")

    # filtfilt applique le filtre dans les deux sens et a besoin d'une marge
    # de bord : ~3 * (ordre * 2 + 1) echantillons minimum.
    min_len = 3 * (2 * params.order + 1)
    if n_samples < min_len:
        raise EmptySignalError(
            f"Signal trop court pour ce filtre : {n_samples} echantillons, "
            f"il en faut au moins {min_len}."
        )


def bandpass_filter(x: np.ndarray, fs: float, params: FilterParameters) -> np.ndarray:
    """Applique le passe-bande sans distorsion de phase.

    La longueur du signal est strictement preservee (exigence testee).
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    validate_filter(fs, params, x.size)

    nyquist = fs / 2.0
    sos = sps.butter(
        params.order,
        [params.lowcut_hz / nyquist, params.highcut_hz / nyquist],
        btype="bandpass",
        output="sos",
    )
    return sps.sosfiltfilt(sos, x)


def frequency_response(fs: float, params: FilterParameters, n_points: int = 2048):
    """Reponse en frequence du filtre : sert a produire la figure du rapport."""
    nyquist = fs / 2.0
    sos = sps.butter(
        params.order,
        [params.lowcut_hz / nyquist, params.highcut_hz / nyquist],
        btype="bandpass",
        output="sos",
    )
    w, h = sps.sosfreqz(sos, worN=n_points, fs=fs)
    # filtfilt applique le filtre deux fois : le gain est donc |H|^2.
    return w, np.abs(h) ** 2
