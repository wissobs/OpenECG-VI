"""Acces a la base MIT-BIH Arrhythmia Database via WFDB.

Trois notions a bien distinguer (question classique de soutenance) :

  1. le SIGNAL COMPLET charge depuis MIT-BIH -> tout l'enregistrement en memoire ;
  2. les ECHANTILLONS PROGRESSIVEMENT TRANSMIS par le simulateur -> ce qu'un
     vrai convertisseur analogique-numerique produirait, un point a la fois ;
  3. les DONNEES VISIBLES DANS LE TAMPON -> une fenetre glissante de quelques
     secondes, c'est-a-dire ce qu'un oscilloscope afficherait.

Ce module ne s'occupe que du point 1.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np

from src.utils.exceptions import (
    EmptySignalError,
    InvalidChannelError,
    RecordNotFoundError,
)
from src.utils.logging_setup import get_logger

logger = get_logger(__name__)

# Quelques enregistrements de reference. 100 = rythme sinusal normal,
# 208 = arythmie marquee : le contenu du signal change les taux de compression.
SUGGESTED_RECORDS: List[str] = ["100", "101", "103", "106", "119", "203", "208", "232"]


@dataclass
class EcgRecord:
    """Un enregistrement ECG charge, avec ses metadonnees."""

    record_name: str
    channel: int
    channel_name: str
    signal: np.ndarray        # signal physique en mV (float64)
    raw_signal: np.ndarray    # signal brut du convertisseur (int16, unites ADC)
    fs: float
    units: str
    annotation_samples: np.ndarray
    annotation_symbols: np.ndarray

    @property
    def n_samples(self) -> int:
        return int(self.signal.size)

    @property
    def duration(self) -> float:
        """Duree en secondes."""
        return self.n_samples / self.fs

    def segment(self, seconds: float) -> "EcgRecord":
        """Extrait les `seconds` premieres secondes.

        Sert a garantir que toutes les methodes de compression sont comparees
        sur exactement le meme segment.
        """
        n = min(int(seconds * self.fs), self.n_samples)
        if n <= 0:
            raise EmptySignalError("La duree demandee produit un segment vide.")
        mask = self.annotation_samples < n
        return EcgRecord(
            record_name=self.record_name,
            channel=self.channel,
            channel_name=self.channel_name,
            signal=self.signal[:n].copy(),
            raw_signal=self.raw_signal[:n].copy(),
            fs=self.fs,
            units=self.units,
            annotation_samples=self.annotation_samples[mask].copy(),
            annotation_symbols=self.annotation_symbols[mask].copy(),
        )

    def describe(self) -> dict:
        return {
            "record_name": self.record_name,
            "channel": self.channel,
            "channel_name": self.channel_name,
            "fs_hz": self.fs,
            "n_samples": self.n_samples,
            "duration_s": round(self.duration, 3),
            "units": self.units,
            "n_annotations": int(self.annotation_samples.size),
        }


class RecordLoader:
    """Charge un enregistrement, depuis le cache local ou depuis PhysioNet."""

    def __init__(self, raw_dir: Path):
        self.raw_dir = Path(raw_dir)
        self.raw_dir.mkdir(parents=True, exist_ok=True)

    def available_local(self) -> List[str]:
        """Enregistrements deja presents dans le cache local."""
        return sorted({p.stem for p in self.raw_dir.glob("*.hea")})

    def download(self, record_name: str) -> None:
        """Telecharge un enregistrement depuis PhysioNet vers le cache local."""
        import wfdb

        try:
            wfdb.dl_database("mitdb", str(self.raw_dir), records=[record_name])
        except Exception as exc:  # pas de reseau, nom invalide...
            raise RecordNotFoundError(
                f"Impossible de telecharger l'enregistrement '{record_name}'. "
                f"Verifiez votre connexion Internet ou placez les fichiers "
                f"{record_name}.dat/.hea/.atr dans {self.raw_dir}. ({exc})"
            ) from exc

    def load(self, record_name: str, channel: int = 0,
             allow_download: bool = True) -> EcgRecord:
        """Charge signal + annotations + frequence d'echantillonnage."""
        import wfdb

        header = self.raw_dir / f"{record_name}.hea"
        if not header.exists():
            if not allow_download:
                raise RecordNotFoundError(
                    f"Enregistrement '{record_name}' absent de {self.raw_dir} "
                    f"et le telechargement est desactive."
                )
            logger.info("Enregistrement %s absent du cache, telechargement...", record_name)
            self.download(record_name)

        path = str(self.raw_dir / record_name)
        try:
            record = wfdb.rdrecord(path)
        except Exception as exc:
            raise RecordNotFoundError(
                f"Fichier local incomplet pour '{record_name}' "
                f"(il faut .hea, .dat et .atr). ({exc})"
            ) from exc

        n_channels = record.p_signal.shape[1]
        if not 0 <= channel < n_channels:
            raise InvalidChannelError(
                f"Canal {channel} invalide : l'enregistrement '{record_name}' "
                f"possede {n_channels} canaux (0 a {n_channels - 1})."
            )

        signal = np.asarray(record.p_signal[:, channel], dtype=np.float64)
        if signal.size == 0:
            raise EmptySignalError(f"Le signal de '{record_name}' est vide.")

        # Signal brut du convertisseur : entiers. C'est la baseline honnete
        # pour juger zlib (les entiers correles se compressent, pas les float64).
        if record.d_signal is not None:
            raw = np.asarray(record.d_signal[:, channel], dtype=np.int16)
        else:
            gain = float(record.adc_gain[channel])
            baseline = float(record.baseline[channel])
            raw = np.round(signal * gain + baseline).astype(np.int16)

        ann_samples = np.array([], dtype=np.int64)
        ann_symbols = np.array([], dtype="<U2")
        try:
            ann = wfdb.rdann(path, "atr")
            ann_samples = np.asarray(ann.sample, dtype=np.int64)
            ann_symbols = np.asarray(ann.symbol)
        except Exception:
            logger.warning("Pas d'annotations .atr pour %s.", record_name)

        return EcgRecord(
            record_name=record_name,
            channel=channel,
            channel_name=str(record.sig_name[channel]),
            signal=signal,
            raw_signal=raw,
            fs=float(record.fs),
            units=str(record.units[channel]),
            annotation_samples=ann_samples,
            annotation_symbols=ann_symbols,
        )
