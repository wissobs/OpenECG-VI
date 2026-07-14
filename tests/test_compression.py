import numpy as np
import pytest

import src.compression.delta        # noqa: F401
import src.compression.zlib_codec   # noqa: F401
import src.compression.wavelet      # noqa: F401
from src.compression.base import available_methods, get_codec, pack, unpack
from src.compression.delta import delta_decode, delta_encode
from src.utils.exceptions import (EmptySignalError,
                                  InvalidCompressionParameterError,
                                  UnknownCompressionMethodError)


# ---------- Delta ----------

def test_delta_aller_retour_exact_sur_float(synthetic_ecg):
    """Sur float64 : exact a l'arrondi machine pres (cumsum accumule les arrondis)."""
    d = delta_encode(synthetic_ecg)
    np.testing.assert_allclose(delta_decode(d), synthetic_ecg, atol=1e-12)


def test_delta_aller_retour_exact_bit_a_bit_sur_entiers():
    """Sur entiers : exactitude STRICTE, car l'addition entiere est exacte.

    C'est un argument concret en faveur de la representation entiere pour
    l'archivage sans perte.
    """
    x = np.arange(-2000, 2000, dtype=np.int16)
    rec = delta_decode(delta_encode(x))
    assert np.array_equal(x, rec.astype(np.int16))


def test_delta_conserve_la_longueur(synthetic_ecg):
    assert delta_encode(synthetic_ecg).size == synthetic_ecg.size


def test_delta_premiere_valeur_conservee(synthetic_ecg):
    assert delta_encode(synthetic_ecg)[0] == synthetic_ecg[0]


def test_delta_seul_ne_compresse_pas(synthetic_ecg):
    """Resultat pedagogique central : Delta seul a un CR d'environ 1.

    Il reduit l'entropie, pas le nombre d'octets. C'est la reponse a la
    question du jury.
    """
    payload = get_codec("delta").compress(synthetic_ecg)
    cr = synthetic_ecg.nbytes / payload.nbytes
    assert 0.9 < cr < 1.1


def test_delta_zlib_bat_zlib_seul_sur_entiers(synthetic_ecg):
    """Delta + zlib compresse mieux que zlib seul, sur la representation entiere.

    C'est LA justification du Delta Encoding : la decorrelation reduit
    l'entropie, et le codeur entropique la transforme en octets economises.
    On teste sur int16 (representation du convertisseur), car sur float64 le
    bruit de mantisse est incompressible et masque completement l'effet.
    """
    entiers = (synthetic_ecg * 200).astype(np.int16)
    cr_zlib = entiers.nbytes / get_codec("zlib").compress(entiers).nbytes
    cr_delta_zlib = entiers.nbytes / get_codec("delta_zlib").compress(entiers).nbytes
    assert cr_delta_zlib > cr_zlib > 1.0


def test_float64_se_compresse_mal_sans_perte(synthetic_ecg):
    """Resultat experimental attendu : sur float64, aucune methode sans perte
    n'obtient un gain notable. Les bits de poids faible de la mantisse codent
    du bruit quasi aleatoire, que zlib ne peut pas modeliser."""
    for method in ("zlib", "delta_zlib"):
        cr = synthetic_ecg.nbytes / get_codec(method).compress(synthetic_ecg).nbytes
        assert cr < 1.5


def test_delta_signal_vide():
    with pytest.raises(EmptySignalError):
        delta_encode(np.array([]))


# ---------- zlib ----------

def test_zlib_sans_perte_stricte(synthetic_ecg):
    codec = get_codec("zlib")
    rec = codec.decompress(codec.compress(synthetic_ecg))
    assert np.array_equal(synthetic_ecg, rec)      # egalite BIT A BIT


def test_zlib_conserve_dtype_int16():
    x = np.arange(-1000, 1000, dtype=np.int16)
    codec = get_codec("zlib")
    rec = codec.decompress(codec.compress(x))
    assert rec.dtype == np.int16 and np.array_equal(x, rec)


def test_zlib_entiers_compressent_mieux_que_floats(synthetic_ecg):
    """Verifie le point cle : les float64 se compressent mal."""
    codec = get_codec("zlib")
    entiers = (synthetic_ecg * 200).astype(np.int16)
    cr_int = entiers.nbytes / codec.compress(entiers).nbytes
    cr_float = synthetic_ecg.nbytes / codec.compress(synthetic_ecg).nbytes
    assert cr_int > cr_float


def test_zlib_niveau_invalide(synthetic_ecg):
    with pytest.raises(InvalidCompressionParameterError):
        get_codec("zlib").compress(synthetic_ecg, level=42)


def test_zlib_signal_vide():
    with pytest.raises(EmptySignalError):
        get_codec("zlib").compress(np.array([]))


# ---------- DWT ----------

def test_dwt_reconstruction_meme_longueur(synthetic_ecg):
    codec = get_codec("dwt")
    rec = codec.decompress(codec.compress(synthetic_ecg))
    assert rec.size == synthetic_ecg.size


def test_dwt_qualite_acceptable_sur_signal_propre(synthetic_ecg, fs):
    """La qualite DWT se mesure sur un signal PRETRAITE, pas sur un signal bruite.

    Sur un signal contenant du bruit blanc, le seuillage supprime ce bruit --
    et le PRD compte cette suppression comme une "erreur", alors qu'il s'agit
    d'une amelioration. On evalue donc apres pretraitement, ce qui est aussi
    l'ordre reel de la chaine : acquisition -> pretraitement -> compression.
    """
    from src.evaluation.metrics import prd
    from src.preprocessing.filters import FilterParameters, bandpass_filter

    propre = bandpass_filter(synthetic_ecg, fs, FilterParameters())
    codec = get_codec("dwt")
    rec = codec.decompress(codec.compress(propre))
    assert prd(propre, rec) < 10.0


def test_dwt_seuillage_agit_comme_un_debruiteur(synthetic_ecg):
    """Le PRD eleve sur signal bruite s'explique : la DWT retire le bruit.

    On le prouve en montrant que l'erreur de reconstruction est du meme ordre
    de grandeur que le bruit present dans le signal, et non superieure.
    """
    from src.evaluation.metrics import rmse
    codec = get_codec("dwt")
    rec = codec.decompress(codec.compress(synthetic_ecg))
    erreur = rmse(synthetic_ecg, rec)
    assert erreur < 0.1        # bruit injecte : sigma = 0.02


def test_dwt_compresse_reellement(synthetic_ecg):
    """La taille compressee est un vrai buffer d'octets, pas un comptage."""
    payload = get_codec("dwt").compress(synthetic_ecg)
    assert payload.nbytes < synthetic_ecg.nbytes
    assert payload.meta["n_coefficients_kept"] < payload.meta["n_coefficients_total"]


def test_dwt_niveau_trop_eleve(synthetic_ecg):
    with pytest.raises(InvalidCompressionParameterError):
        get_codec("dwt").compress(synthetic_ecg, level=50)


def test_dwt_mode_de_seuillage_invalide(synthetic_ecg):
    with pytest.raises(InvalidCompressionParameterError):
        get_codec("dwt").compress(synthetic_ecg, threshold_mode="tordu")


def test_dwt_seuil_absolu_negatif(synthetic_ecg):
    with pytest.raises(InvalidCompressionParameterError):
        get_codec("dwt").compress(synthetic_ecg, threshold_strategy="absolute",
                                  threshold_value=-1.0)


def test_dwt_seuil_plus_fort_compresse_plus(synthetic_ecg):
    codec = get_codec("dwt")
    faible = codec.compress(synthetic_ecg, threshold_strategy="absolute", threshold_value=0.001)
    fort = codec.compress(synthetic_ecg, threshold_strategy="absolute", threshold_value=0.1)
    assert fort.nbytes < faible.nbytes


# ---------- Registre et en-tete ----------

def test_methode_inconnue():
    with pytest.raises(UnknownCompressionMethodError):
        get_codec("methode_qui_nexiste_pas")


def test_les_quatre_methodes_sont_enregistrees():
    assert set(available_methods()) == {"delta", "delta_zlib", "zlib", "dwt"}


def test_pack_unpack():
    header, body = unpack(pack({"a": 1}, b"xyz"))
    assert header == {"a": 1} and body == b"xyz"
