# OpenECG-VI

Instrument virtuel open source pour l'acquisition simulée, le prétraitement, la compression et l'évaluation de signaux électrocardiographiques issus de la base **MIT-BIH Arrhythmia Database**.

Projet réalisé dans le cadre du cours *Data Acquisition and Virtual Instrumentation*.




---

## 1. Problématique

> Comment concevoir un instrument virtuel open source capable de réduire efficacement la taille des signaux ECG tout en préservant les informations diagnostiques essentielles ?

Un enregistrement ECG en Holter produit plusieurs dizaines de mégaoctets par jour et par patient. Réduire ce volume est nécessaire pour le stockage et la transmission — mais toute compression avec perte dégrade le signal. Le cœur du projet est donc de **mesurer honnêtement ce compromis**, et non d'annoncer un taux de compression flatteur.

## 2. Objectifs

- Importer des enregistrements ECG de la base MIT-BIH (signal, annotations, fréquence d'échantillonnage)
- Simuler une acquisition temps réel échantillon par échantillon, avec tampon circulaire
- Prétraiter le signal (passe-bande 0,5–40 Hz, suppression de la dérive, normalisation)
- Compresser selon trois approches : Delta Encoding, zlib, ondelettes (DWT)
- Reconstruire et évaluer la qualité (CR, RMSE, PRD, temps d'exécution)
- Comparer les méthodes sur des données identiques
- Exporter les signaux, les paramètres et les résultats (CSV, JSON, SQLite)
- Le tout dans une interface graphique PyQt6

## 3. Fonctionnalités

**Obligatoires**

| | |
|---|---|
| Acquisition | chargement MIT-BIH, simulation temps réel, tampon circulaire, contrôles start/pause/stop, vitesse réglable |
| Prétraitement | Butterworth 0,5–40 Hz, `sosfiltfilt` (phase préservée), normalisation z-score ou min-max |
| Compression | Delta Encoding, Delta+zlib, zlib, DWT avec seuillage paramétrable |
| Évaluation | CR, RMSE, PRD, SNR, tailles réelles en octets, temps de compression/décompression |
| Comparaison | tableau des 4 méthodes sur données identiques + conclusion automatique prudente |
| Export | CSV, JSON, SQLite avec rechargement d'expériences |
| Interface | PyQt6 + PyQtGraph, 3 graphiques liés, gestion d'erreurs |

**Bonus**

- Détection des complexes QRS, estimation de la fréquence cardiaque, comparaison aux annotations MIT-BIH (sensibilité, précision, F1)
- Compression adaptative : recommandation d'une méthode à partir de caractéristiques du signal (variance, énergie, bruit estimé, mobilité de Hjorth), avec justification explicite

## 4. Architecture

```
MIT-BIH  →  Acquisition simulée  →  Prétraitement  →  Compression  →  Reconstruction
                (QTimer,              (Butterworth      (Delta /
             tampon circulaire)        filtfilt)      zlib / DWT)
                                                            ↓
        Export (CSV/JSON/SQLite)  ←  Évaluation (CR, RMSE, PRD, temps)
```

**Principe de conception : séparation stricte entre logique métier et interface.**
Aucun module de `src/` (hors `src/gui/`) n'importe PyQt6. Toute la chaîne de traitement est donc testable et exécutable sans interface graphique — c'est ce que fait `examples/run_pipeline.py`.

**Contrat commun de compression.** Les quatre codecs implémentent la même interface et produisent un objet `CompressedPayload` dont la taille est **la longueur d'un buffer d'octets réellement construit**. Il est donc impossible d'annoncer une compression qui n'a pas eu lieu.

## 5. Technologies

Python · NumPy · SciPy · WFDB · zlib · PyWavelets · PyQt6 · PyQtGraph · Pandas · SQLite · Matplotlib · pytest

## 6. Installation

**Prérequis :** Python 3.10 ou supérieur.

```bash
git clone <url-du-depot>
cd OpenECG-VI
```

Création de l'environnement virtuel :

```bash
# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate

# Windows (PowerShell)
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Installation des dépendances :

```bash
pip install -r requirements.txt
```

## 7. Lancement

```bash
python main.py
```

Chaîne complète en ligne de commande, sans interface graphique :

```bash
python examples/run_pipeline.py --record 100 --seconds 10
```

Protocole expérimental complet (génère les fichiers de `results/`) :

```bash
python examples/benchmark_compression.py
python examples/generate_figures.py
```

## 8. Données MIT-BIH

Les enregistrements sont téléchargés automatiquement depuis PhysioNet au premier chargement et mis en cache dans `data/raw/`.

**En cas d'absence de connexion**, placez manuellement les trois fichiers d'un enregistrement dans `data/raw/` :

```
data/raw/100.hea    # en-tête (fréquence, gains, canaux)
data/raw/100.dat    # signal
data/raw/100.atr    # annotations des battements
```

Téléchargement manuel : <https://physionet.org/content/mitdb/>

Enregistrements suggérés : `100` (rythme sinusal normal), `208` (arythmie marquée). Comparer les deux montre que le taux de compression dépend du contenu du signal.

## 9. Exemple d'utilisation

1. Sélectionner l'enregistrement `100`, canal `0`, segment `10 s` → **Charger**
2. **Démarrer** → l'acquisition simulée défile dans le graphique du haut
3. **Prétraiter** → le signal filtré apparaît (dérive supprimée)
4. Choisir `dwt`, ondelette `db4`, niveau `4`, seuillage `soft`/`universal` → **Compresser**
5. **Comparer les 4 méthodes** → tableau + conclusion
6. **Exporter** → CSV, JSON et sauvegarde SQLite

## 10. Méthodes de compression

### Delta Encoding

`d(n) = x(n) − x(n−1)`, avec `x(0)` conservé. Reconstruction par somme cumulée.

**Delta seul ne compresse pas.** Stocker N−1 différences dans le même type que les N valeurs d'origine donne le même nombre d'octets. Delta ne réduit pas la *taille*, il réduit l'*entropie* : un ECG varie lentement, donc les différences sont petites et concentrées autour de zéro. C'est un codeur entropique (zlib) qui convertit cette faible entropie en octets économisés. Le projet implémente donc **les deux variantes** et les compare — les résultats sont sans ambiguïté (voir §12).

### zlib

DEFLATE = LZ77 (répétitions) + Huffman (entropie). Reconstruction strictement identique, vérifiée par `np.array_equal`.

**zlib est peu performant sur des float64.** Un float64 IEEE-754 réserve 52 bits à la mantisse, dont les bits de poids faible encodent le bruit de mesure : ils sont quasi aléatoires. zlib cherche des motifs répétés et n'en trouve presque aucun. Sur les entiers du convertisseur (`int16`), au contraire, les octets de poids fort sont fortement redondants d'un échantillon à l'autre — et zlib compresse réellement.

### Ondelettes (DWT)

`signal → DWT → seuillage → stockage sparse → IDWT → évaluation`

Un ECG n'est pas stationnaire : le QRS est une transition brève et brutale, les ondes P et T sont lentes. La DWT donne une représentation temps-fréquence où peu de coefficients portent l'essentiel de l'énergie. On choisit `db4` parce que sa forme ressemble morphologiquement au complexe QRS.

**Mettre des coefficients à zéro ne compresse rien.** Le tableau garde la même taille en mémoire. La compression n'existe que si l'on définit une représentation réellement stockable. Ici : valeurs conservées en `float32` + indices en `uint32` + en-tête JSON (ondelette, niveau, seuil, longueurs de chaque niveau, longueur du signal), le tout passé dans zlib. La taille compressée est `len(blob)` — un vrai buffer.

## 11. Métriques

| Métrique | Formule | Interprétation |
|---|---|---|
| **CR** | taille originale / taille compressée | > 1 = gain |
| **RMSE** | `√((1/N)·Σ(xᵢ − x̂ᵢ)²)` | erreur **absolue**, en mV |
| **PRD** | `√(Σ(xᵢ − x̂ᵢ)² / Σxᵢ²) × 100` | erreur **relative**, en % |

Le RMSE dépend de l'amplitude du signal ; le PRD, étant un rapport d'énergies, est comparable entre enregistrements. **En compression ECG, le PRD est la métrique de référence.**

Repères indicatifs (littérature, sans valeur de certification) : PRD < 2 % très bonne qualité ; 2–9 % acceptable ; > 9 % dégradation potentiellement visible.

## 12. Résultats

> Les valeurs ci-dessous ont été **calculées** par `examples/benchmark_compression.py`. Elles sont reproductibles (graine fixe). Les fichiers bruts sont dans `results/`.
> **Ces mesures ont été obtenues sur un ECG synthétique**, la base MIT-BIH n'ayant pas été accessible depuis l'environnement d'exécution. Relancer le script sur une machine connectée régénère automatiquement les tableaux avec les données réelles.

**Signal prétraité (float64, mV) — 10 s, 3600 échantillons**

| Méthode | Taille orig. | Taille compr. | CR | Réduction | RMSE (mV) | PRD (%) | Compr. (ms) | Décompr. (ms) | Reconstruction |
|---|---|---|---|---|---|---|---|---|---|
| delta | 28 800 o | 28 849 o | **0,998** | −0,17 % | 0 | 0 | 0,06 | 0,03 | exacte (arrondi machine) |
| delta_zlib | 28 800 o | 27 359 o | 1,053 | 5,00 % | 0 | 0 | 0,91 | 0,18 | exacte (arrondi machine) |
| zlib | 28 800 o | 27 524 o | 1,046 | 4,43 % | 0 | 0 | 0,77 | 0,16 | exacte (bit à bit) |
| dwt | 28 800 o | 9 618 o | **2,994** | 66,60 % | 0,000935 | **0,643** | 1,01 | 0,16 | avec perte |

**Représentation entière du convertisseur (int16)**

| Méthode | Taille orig. | Taille compr. | CR | Réduction |
|---|---|---|---|---|
| delta | 7 200 o | 7 247 o | **0,994** | −0,65 % |
| delta_zlib | 7 200 o | 3 286 o | **2,191** | 54,36 % |
| zlib | 7 200 o | 4 010 o | 1,796 | 44,31 % |

**Compromis CR / PRD (DWT db4, niveau 4, seuillage doux)**

| Coefficients supprimés | Conservés | CR | PRD (%) |
|---|---|---|---|
| 50 % | 1928 | 2,66 | 0,34 |
| 70 % | 1250 | 4,03 | 1,57 |
| 80 % | 910 | 5,47 | 2,49 |
| 90 % | 571 | 8,45 | 5,39 |
| 95 % | 401 | 11,64 | 9,31 |
| 99 % | 265 | 16,66 | **38,50** |

### Ce que ces chiffres démontrent

1. **Delta seul ne compresse pas** — CR = 0,994, il *augmente* même la taille (l'en-tête). Confirmation expérimentale directe.
2. **Delta + zlib bat zlib seul** sur int16 : 2,19 contre 1,80, soit **+22 %**. La décorrélation préalable améliore réellement le codage entropique — c'est la justification du Delta Encoding.
3. **Les float64 se compressent mal sans perte** : CR ≈ 1,05, contre 1,80 sur int16 pour la même méthode. Le bruit de mantisse est incompressible.
4. **La DWT offre le meilleur compromis** : CR = 3,0 pour un PRD de 0,64 %.
5. **Le compromis est réglable et non linéaire** : la qualité reste excellente jusqu'à CR ≈ 8, puis la dégradation s'emballe (PRD 5,4 % → 38,5 % entre 90 % et 99 % de coefficients supprimés).

**Aucune méthode n'est meilleure dans l'absolu.** Un archivage à valeur légale exige une reconstruction exacte (zlib ou Delta+zlib). Une transmission télémédicale tolère une perte contrôlée et privilégiera la DWT.

Figures : `results/figures/`

## 13. Tests et validation

### Exécution du plan de test

```bash
python run_test_plan.py
```

Le script exécute la campagne complète, rend un verdict **CONFORME** ou **NON CONFORME**, et génère un procès-verbal horodaté dans `tests/reports/`.

```bash
python run_test_plan.py --quick        # tests unitaires seulement
python run_test_plan.py --no-network   # ignore la vérification MIT-BIH
```

### Exécution directe de pytest

```bash
pytest -q                          # suite complète
pytest -v                          # détail de chaque test
pytest tests/test_compression.py   # un module
pytest -k "delta"                  # tests dont le nom contient "delta"
```

### Couverture

**80 tests** répartis en 7 modules unitaires et 1 module d'intégration. Aucun ne requiert de connexion Internet ni d'affichage graphique.


## 14. Structure du dépôt

```
OpenECG-VI/
├── main.py                     point d'entrée (lance la GUI)
├── run_test_plan.py            exécution du plan de test + procès-verbal
├── requirements.txt
├── pytest.ini
├── config/default.json         paramètres par défaut
├── data/
│   ├── raw/                    cache des enregistrements MIT-BIH
│   └── exported/               exports CSV/JSON + base SQLite
├── src/
│   ├── acquisition/            record_loader, circular_buffer, simulator
│   ├── preprocessing/          filters, normalization, pipeline
│   ├── compression/            base (contrat), delta, zlib_codec, wavelet
│   ├── evaluation/             metrics, comparator
│   ├── analysis/               qrs_detection, adaptive (bonus)
│   ├── storage/                exporters, experiment_db
│   ├── gui/                    main_window, plot_panel, control_panel, metrics_panel
│   └── utils/                  config, exceptions, logging, sizing
├── tests/                      80 tests pytest
│   └── reports/                procès-verbaux de test horodatés
├── examples/                   run_pipeline, benchmark_compression, generate_figures
├── results/                    tableaux CSV, JSON, figures
└── documentation/              rapport technique, plan de test, matrice de traçabilité
```

## 15. Limites

- **Acquisition simulée, pas réelle.** Aucun matériel d'acquisition n'est utilisé ; le signal est rejoué depuis un fichier. Un vrai système devrait gérer la dérive d'horloge du convertisseur, les pertes de paquets et les artefacts d'électrodes.
- **Le prétraitement n'est pas causal.** `filtfilt` filtre le signal dans les deux sens : il a besoin du futur. Il ne peut donc pas s'appliquer en temps réel échantillon par échantillon. Le pipeline s'applique sur un segment complet, pas sur le flux.
- **La détection QRS est simplifiée.** Elle n'implémente pas l'ensemble des seuils adaptatifs de Pan-Tompkins et se dégrade sur les arythmies sévères.
- **Le PRD pénalise le débruitage.** Sur un signal bruité, le seuillage par ondelettes retire du bruit — et le PRD compte cette suppression comme une *erreur*, alors qu'il s'agit d'une amélioration. C'est pourquoi la qualité est évaluée sur le signal **prétraité**.
- **Aucune validation clinique.** Le fait qu'un signal reconstruit ait un PRD faible ne garantit pas que les critères diagnostiques (durée du QRS, segment ST) soient préservés. Seule une validation par des cardiologues le déterminerait.

## 16. Améliorations possibles

- Compression par transformée en ondelettes **entière** (lifting scheme) : permettrait un mode sans perte réellement efficace
- Quantification des coefficients + codage arithmétique, au lieu du stockage sparse + zlib
- Compression multi-canaux exploitant la corrélation entre dérivations
- Filtrage causal (RIF ou Kalman) pour un prétraitement applicable au fil de l'eau
- Validation de la préservation des critères diagnostiques (durée QRS, amplitude ST) en plus du PRD
- Avec un vrai matériel ECG : gestion des artefacts d'électrodes, de la dérive d'horloge et des pertes de paquets

## 17. Licence et données

Code : projet universitaire, open source.
Données : MIT-BIH Arrhythmia Database (PhysioNet), à citer selon les conditions de PhysioNet.

