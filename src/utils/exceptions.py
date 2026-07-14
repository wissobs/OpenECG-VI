"""Exceptions metier d'OpenECG-VI.

On definit nos propres exceptions plutot que de laisser remonter des
erreurs brutes (IndexError, ValueError de SciPy...) : l'interface graphique
peut ainsi afficher un message comprehensible par l'utilisateur.
"""


class OpenEcgError(Exception):
    """Classe de base : la GUI n'attrape que celle-ci."""


class RecordNotFoundError(OpenEcgError):
    """L'enregistrement MIT-BIH est introuvable (local et distant)."""


class InvalidChannelError(OpenEcgError):
    """Le canal demande n'existe pas dans l'enregistrement."""


class EmptySignalError(OpenEcgError):
    """Le signal est vide ou trop court pour l'operation demandee."""


class InvalidFilterParameterError(OpenEcgError):
    """Frequences de coupure incompatibles avec la frequence de Nyquist."""


class UnknownCompressionMethodError(OpenEcgError):
    """La methode de compression demandee n'est pas enregistree."""


class InvalidCompressionParameterError(OpenEcgError):
    """Parametre de compression invalide (seuil negatif, niveau trop grand...)."""


class MetricError(OpenEcgError):
    """Impossible de calculer une metrique (signal d'energie nulle...)."""


class ExportError(OpenEcgError):
    """Le dossier d'export est inaccessible ou l'ecriture a echoue."""


class AcquisitionError(OpenEcgError):
    """Operation d'acquisition invalide (demarrage sans signal charge...)."""
