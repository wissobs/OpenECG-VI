# Contribution

## Environnement de développement

```bash
python -m venv .venv
source .venv/bin/activate          # macOS / Linux
.venv\Scripts\Activate.ps1         # Windows
pip install -r requirements.txt
```

## Avant toute contribution

Le plan de test doit rendre un verdict **CONFORME** :

```bash
python run_test_plan.py
```

Une contribution ne peut être intégrée si un test échoue.

## Conventions de code

| Élément | Convention |
|---|---|
| Style | PEP 8 |
| Longueur de ligne | 100 caractères |
| Nommage des modules | `snake_case` |
| Nommage des classes | `PascalCase` |
| Docstrings | Toute fonction publique en possède une, expliquant le *pourquoi* et non seulement le *quoi* |
| Exceptions | Dériver de `OpenEcgError`, jamais lever `Exception` directement |

## Ajout d'une méthode de compression

Toute nouvelle méthode doit :

1. hériter de `Codec` (`src/compression/base.py`) ;
2. produire un `CompressedPayload` dont la taille est celle d'un buffer d'octets **effectivement construit** ;
3. s'enregistrer via `register()` ;
4. faire l'objet de tests dans `tests/test_compression.py`, couvrant au minimum : aller-retour, taille réelle, rejet des paramètres invalides.

Le contrat `CompressedPayload` est la garantie centrale du projet : aucune taille ne peut être annoncée sans buffer correspondant.

## Ajout d'un test

Les tests ne doivent dépendre :

- ni du réseau (utiliser la fixture `synthetic_ecg`) ;
- ni de PyQt6 (la logique métier en est indépendante).

Après ajout, mettre à jour :

- `documentation/plan_de_test.md` (inventaire) ;
- `documentation/matrice_tracabilite.md` (traçabilité de l'exigence couverte).

## Structure du dépôt

```
src/            code source, aucun import de PyQt6 hors src/gui/
tests/          tests pytest, sans dépendance réseau ni Qt
examples/       scripts exécutables
documentation/  rapport technique, plan de test, matrice de traçabilité
results/        tableaux et figures générés
```
