"""Execution du plan de test et generation du proces-verbal.

Ce script execute la campagne de test complete et produit un rapport horodate
dans `tests/reports/`. Ce rapport constitue la preuve de validation a joindre
a chaque livraison.

Usage :
    python run_test_plan.py                 # campagne complete
    python run_test_plan.py --quick         # tests unitaires seulement
    python run_test_plan.py --no-network    # ignore les tests reseau

Sortie :
    tests/reports/rapport_<horodatage>.md    proces-verbal lisible
    tests/reports/rapport_<horodatage>.json  donnees brutes
    tests/reports/derniere_execution.md      copie du dernier rapport
"""

import argparse
import json
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

RACINE = Path(__file__).resolve().parent
RAPPORTS = RACINE / "tests" / "reports"
RAPPORTS.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------
# Definition de la campagne
# --------------------------------------------------------------------------

CAMPAGNE = [
    {
        "id": "TU-01",
        "titre": "Tampon circulaire",
        "cible": "tests/test_circular_buffer.py",
        "categorie": "unitaire",
        "objectif": "Comportement FIFO, bouclage, axe temporel, capacite bornee",
    },
    {
        "id": "TU-02",
        "titre": "Pretraitement",
        "cible": "tests/test_preprocessing.py",
        "categorie": "unitaire",
        "objectif": "Attenuation de la derive et du bruit, preservation de la bande utile, "
                    "validation des parametres",
    },
    {
        "id": "TU-03",
        "titre": "Compression",
        "cible": "tests/test_compression.py",
        "categorie": "unitaire",
        "objectif": "Aller-retour des quatre codecs, exactitude, tailles reelles, "
                    "rejet des parametres invalides",
    },
    {
        "id": "TU-04",
        "titre": "Metriques",
        "cible": "tests/test_metrics.py",
        "categorie": "unitaire",
        "objectif": "Valeurs analytiques de CR, RMSE et PRD ; gestion des cas limites",
    },
    {
        "id": "TU-05",
        "titre": "Acquisition",
        "cible": "tests/test_acquisition.py",
        "categorie": "unitaire",
        "objectif": "Absence de derive temporelle, machine a etats, borne du tampon",
    },
    {
        "id": "TU-06",
        "titre": "Stockage",
        "cible": "tests/test_storage.py",
        "categorie": "unitaire",
        "objectif": "Relecture des exports CSV et JSON, persistance SQLite, "
                    "gestion des erreurs d'ecriture",
    },
    {
        "id": "TU-07",
        "titre": "Analyse",
        "cible": "tests/test_analysis.py",
        "categorie": "unitaire",
        "objectif": "Detection QRS, metriques de detection, regles de compression adaptative",
    },
    {
        "id": "TI-01",
        "titre": "Integration",
        "cible": "tests/test_integration.py",
        "categorie": "integration",
        "objectif": "Chaine complete de bout en bout, egalite des conditions experimentales",
    },
]

VERIFICATIONS_FONCTIONNELLES = [
    {
        "id": "VF-01",
        "titre": "Pipeline en ligne de commande",
        "commande": [sys.executable, "examples/run_pipeline.py", "--seconds", "10"],
        "attendu": "Tableau comparatif des quatre methodes, conclusion, detection QRS",
        "reseau": False,
    },
    {
        "id": "VF-02",
        "titre": "Protocole experimental complet",
        "commande": [sys.executable, "examples/benchmark_compression.py"],
        "attendu": "Ecriture de results/comparison_float64.csv, comparison_int16.csv, "
                   "dwt_sweep.csv, benchmark_summary.json",
        "reseau": False,
    },
    {
        "id": "VF-03",
        "titre": "Generation des figures",
        "commande": [sys.executable, "examples/generate_figures.py"],
        "attendu": "Six fichiers PNG dans results/figures/",
        "reseau": False,
    },
    {
        "id": "VF-04",
        "titre": "Acces a la base MIT-BIH",
        "commande": [sys.executable, "examples/run_pipeline.py", "--record", "100"],
        "attendu": "Chargement de l'enregistrement 100 depuis le cache ou PhysioNet",
        "reseau": True,
    },
]


# --------------------------------------------------------------------------
# Execution
# --------------------------------------------------------------------------

def executer(commande: list[str], timeout: int = 300) -> dict:
    """Execute une commande et capture son resultat."""
    debut = time.perf_counter()
    try:
        proc = subprocess.run(
            commande, cwd=RACINE, capture_output=True, text=True,
            timeout=timeout, encoding="utf-8", errors="replace",
        )
        duree = time.perf_counter() - debut
        return {
            "code_retour": proc.returncode,
            "succes": proc.returncode == 0,
            "duree_s": round(duree, 2),
            "sortie": proc.stdout[-4000:],
            "erreurs": proc.stderr[-2000:],
        }
    except subprocess.TimeoutExpired:
        return {
            "code_retour": -1, "succes": False,
            "duree_s": round(time.perf_counter() - debut, 2),
            "sortie": "", "erreurs": f"Depassement du delai ({timeout} s).",
        }
    except Exception as exc:
        return {
            "code_retour": -1, "succes": False,
            "duree_s": round(time.perf_counter() - debut, 2),
            "sortie": "", "erreurs": f"{type(exc).__name__} : {exc}",
        }


def compter_tests(sortie: str) -> dict:
    """Extrait le decompte des tests de la sortie pytest."""
    resultat = {"passes": 0, "echecs": 0, "erreurs": 0, "ignores": 0}
    for ligne in sortie.splitlines():
        if " passed" in ligne or " failed" in ligne or " error" in ligne:
            for mot, cle in [("passed", "passes"), ("failed", "echecs"),
                             ("error", "erreurs"), ("skipped", "ignores")]:
                if mot in ligne:
                    morceaux = ligne.replace("=", " ").split()
                    for i, m in enumerate(morceaux):
                        if m.startswith(mot) and i > 0:
                            try:
                                resultat[cle] = int(morceaux[i - 1])
                            except ValueError:
                                pass
    return resultat


def main() -> int:
    parser = argparse.ArgumentParser(description="Execution du plan de test OpenECG-VI")
    parser.add_argument("--quick", action="store_true",
                        help="tests unitaires seulement, sans verifications fonctionnelles")
    parser.add_argument("--no-network", action="store_true",
                        help="ignore les verifications necessitant un acces reseau")
    args = parser.parse_args()

    horodatage = datetime.now()
    stamp = horodatage.strftime("%Y%m%d_%H%M%S")

    print("=" * 74)
    print("  OpenECG-VI — Execution du plan de test")
    print(f"  {horodatage.strftime('%d/%m/%Y a %H:%M:%S')}")
    print("=" * 74)
    print()

    resultats_tests = []
    resultats_verifs = []

    # ---- Campagne de tests ----
    print("CAMPAGNE DE TESTS")
    print("-" * 74)
    for cas in CAMPAGNE:
        print(f"  {cas['id']}  {cas['titre']:<26}", end=" ", flush=True)
        res = executer([sys.executable, "-m", "pytest", cas["cible"], "-q", "--no-header"])
        decompte = compter_tests(res["sortie"])
        res.update(decompte)
        res.update({k: cas[k] for k in ("id", "titre", "cible", "categorie", "objectif")})
        resultats_tests.append(res)

        if res["succes"]:
            print(f"OK      {decompte['passes']:>3} test(s)   {res['duree_s']:>6.2f} s")
        else:
            print(f"ECHEC   {decompte['echecs']} echec(s)  {res['duree_s']:>6.2f} s")

    # ---- Suite complete (decompte global) ----
    print()
    print("  Suite complete", end=" " * 22, flush=True)
    global_res = executer([sys.executable, "-m", "pytest", "tests/", "-q", "--no-header"])
    global_cnt = compter_tests(global_res["sortie"])
    print(f"{'OK' if global_res['succes'] else 'ECHEC':<7} "
          f"{global_cnt['passes']:>3} test(s)   {global_res['duree_s']:>6.2f} s")

    # ---- Verifications fonctionnelles ----
    if not args.quick:
        print()
        print("VERIFICATIONS FONCTIONNELLES")
        print("-" * 74)
        for verif in VERIFICATIONS_FONCTIONNELLES:
            if verif["reseau"] and args.no_network:
                print(f"  {verif['id']}  {verif['titre']:<26} IGNOREE (option --no-network)")
                resultats_verifs.append({**verif, "succes": None, "duree_s": 0,
                                         "sortie": "", "erreurs": "", "code_retour": None})
                continue

            print(f"  {verif['id']}  {verif['titre']:<26}", end=" ", flush=True)
            res = executer(verif["commande"], timeout=600)
            res.update({k: verif[k] for k in ("id", "titre", "attendu", "reseau")})
            res["commande"] = " ".join(verif["commande"][1:])
            resultats_verifs.append(res)
            print(f"{'OK' if res['succes'] else 'ECHEC':<7} {' ' * 12} {res['duree_s']:>6.2f} s")

    # ---- Synthese ----
    tests_ok = all(r["succes"] for r in resultats_tests) and global_res["succes"]
    verifs_ok = all(r["succes"] for r in resultats_verifs if r["succes"] is not None)
    verdict = tests_ok and verifs_ok

    print()
    print("=" * 74)
    print(f"  VERDICT : {'CONFORME' if verdict else 'NON CONFORME'}")
    print(f"  Tests passes : {global_cnt['passes']}"
          f"{'' if not global_cnt['echecs'] else f'  |  Echecs : ' + str(global_cnt['echecs'])}")
    print("=" * 74)

    # ---- Ecriture du proces-verbal ----
    donnees = {
        "horodatage": horodatage.isoformat(timespec="seconds"),
        "verdict": "CONFORME" if verdict else "NON CONFORME",
        "environnement": {
            "python": platform.python_version(),
            "plateforme": platform.platform(),
            "machine": platform.machine(),
        },
        "synthese": {
            "tests_passes": global_cnt["passes"],
            "tests_echoues": global_cnt["echecs"],
            "tests_ignores": global_cnt["ignores"],
            "duree_totale_s": round(sum(r["duree_s"] for r in resultats_tests)
                                    + sum(r["duree_s"] for r in resultats_verifs), 2),
        },
        "campagne": resultats_tests,
        "verifications": resultats_verifs,
    }

    (RAPPORTS / f"rapport_{stamp}.json").write_text(
        json.dumps(donnees, indent=2, ensure_ascii=False), encoding="utf-8")

    markdown = generer_markdown(donnees)
    (RAPPORTS / f"rapport_{stamp}.md").write_text(markdown, encoding="utf-8")
    (RAPPORTS / "derniere_execution.md").write_text(markdown, encoding="utf-8")

    print()
    print(f"  Proces-verbal : tests/reports/rapport_{stamp}.md")
    print(f"  Donnees brutes : tests/reports/rapport_{stamp}.json")
    print()

    return 0 if verdict else 1


def generer_markdown(d: dict) -> str:
    """Produit le proces-verbal au format Markdown."""
    dt = datetime.fromisoformat(d["horodatage"])
    lignes = [
        "# Procès-verbal de test — OpenECG-VI",
        "",
        f"**Date d'exécution :** {dt.strftime('%d/%m/%Y à %H:%M:%S')}",
        f"**Verdict :** {d['verdict']}",
        "",
        "## Environnement d'exécution",
        "",
        "| Paramètre | Valeur |",
        "|---|---|",
        f"| Version de Python | {d['environnement']['python']} |",
        f"| Plateforme | {d['environnement']['plateforme']} |",
        f"| Architecture | {d['environnement']['machine']} |",
        "",
        "## Synthèse",
        "",
        "| Indicateur | Valeur |",
        "|---|---|",
        f"| Tests exécutés avec succès | **{d['synthese']['tests_passes']}** |",
        f"| Tests en échec | {d['synthese']['tests_echoues']} |",
        f"| Tests ignorés | {d['synthese']['tests_ignores']} |",
        f"| Durée totale | {d['synthese']['duree_totale_s']} s |",
        "",
        "## Campagne de tests",
        "",
        "| Réf. | Module | Catégorie | Tests | Durée | Résultat |",
        "|---|---|---|---|---|---|",
    ]
    for r in d["campagne"]:
        statut = "CONFORME" if r["succes"] else "**ÉCHEC**"
        lignes.append(
            f"| {r['id']} | {r['titre']} | {r['categorie']} | {r['passes']} | "
            f"{r['duree_s']} s | {statut} |"
        )

    lignes += ["", "### Objectifs de vérification", ""]
    for r in d["campagne"]:
        lignes.append(f"- **{r['id']} — {r['titre']}** : {r['objectif']}")

    if d["verifications"]:
        lignes += ["", "## Vérifications fonctionnelles", "",
                   "| Réf. | Vérification | Durée | Résultat |", "|---|---|---|---|"]
        for r in d["verifications"]:
            if r["succes"] is None:
                statut = "IGNORÉE"
            elif r["succes"]:
                statut = "CONFORME"
            else:
                statut = "**ÉCHEC**"
            lignes.append(f"| {r['id']} | {r['titre']} | {r['duree_s']} s | {statut} |")

        lignes += ["", "### Résultats attendus", ""]
        for r in d["verifications"]:
            lignes.append(f"- **{r['id']} — {r['titre']}** : {r['attendu']}")

    echecs = [r for r in d["campagne"] if not r["succes"]]
    echecs += [r for r in d["verifications"] if r["succes"] is False]
    if echecs:
        lignes += ["", "## Détail des échecs", ""]
        for r in echecs:
            lignes += [f"### {r['id']} — {r['titre']}", "", "```",
                       (r["erreurs"] or r["sortie"])[-1500:], "```", ""]

    lignes += [
        "",
        "---",
        "",
        "*Procès-verbal généré automatiquement par `run_test_plan.py`. "
        "Ce document constitue la preuve de validation à joindre à la livraison.*",
    ]
    return "\n".join(lignes)


if __name__ == "__main__":
    raise SystemExit(main())
