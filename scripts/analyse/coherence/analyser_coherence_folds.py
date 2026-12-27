"""Coherence de l'age predit, verifiee sur les 5 modeles de fold de chaque modele.

Les tests de coherence (analyser_coherence.py) portent sur UN modele final par
architecture. Ici, on les refait sur les 5 modeles de fold de chaque modele, entraines
sur des donnees un peu differentes. Un defaut present dans les 5 folds est systematique ;
un defaut present dans 1 ou 2 folds vient du hasard de l'entrainement.

Pour chaque modele et chaque fold :
    - age croissant pour chaque biomarqueur pris seul (9 biomarqueurs x 2 sexes = 18),
      au sens strict et avec une tolerance de TOLERANCE an (creux negligeables) ;
    - ecart d'age femme - homme sur le profil de reference (valeurs normales, 50 ans).
Memes profils et memes paliers que analyser_coherence.py.

Modeles de fold : configuration retenue par le reglage (models/reglage/) pour la
logistique, le MLP et le FT-Transformer ; contexte de chaque fold (models/cv_folds/)
pour TabPFN. Resultats dans results/coherence/coherence_folds.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
from tabpfn import TabPFNClassifier

sys.path.insert(0, str(Path(__file__).parents[3]))
from scripts.analyse.coherence.analyser_coherence import (
    SEXES, mesurer_effet_biomarqueurs, tester_profils,
)
from scripts.analyse.fiabilite.analyser_fiabilite import MODELES
from scripts.analyse.fiabilite.analyser_folds_cv import NOMBRE_FOLDS, charger_predicteurs_fold
from src.prediction.prediction_lot import BIOMARQUEURS, predire_lot_tabpfn

DOSSIER_TABPFN = Path("models/cv_folds")
CHEMIN_SORTIE = Path("results/coherence/coherence_folds.json")
CHEMIN_FINAL = Path("results/coherence/coherence.json")
TOLERANCE = 0.1      # un creux de moins de 0,1 an entre deux paliers est tolere


def charger_tabpfn_fold(num_fold):
    """TabPFN du fold : son contexte enregistre par la CV."""
    contexte = np.load(DOSSIER_TABPFN / f"tabpfn_fold_{num_fold}.npz")
    modele = TabPFNClassifier(device="cpu", ignore_pretraining_limits=True)
    modele.fit(contexte["X"], contexte["y"])
    return lambda X, p: predire_lot_tabpfn(modele, X, p)


def resumer_fold(effets, profils):
    """Resultats d'un modele pour un fold, a partir des sorties d'analyser_coherence.

    Parameters
    ----------
    effets : dict
        sexe -> biomarqueur -> {ages, effet, croissant}.
    profils : dict
        sexe -> {age_profil_normal, ...}.
    """
    non_croissants, non_croissants_tolerance = [], []
    for sexe in SEXES:
        for bio in BIOMARQUEURS:
            ages = np.array(effets[sexe][bio]["ages"])
            if not effets[sexe][bio]["croissant"]:
                non_croissants.append(f"{bio} ({sexe})")
            if np.any(np.diff(ages) < -TOLERANCE):
                non_croissants_tolerance.append(f"{bio} ({sexe})")
    total = len(SEXES) * len(BIOMARQUEURS)
    return {
        "croissants": total - len(non_croissants),
        "croissants_tolerance": total - len(non_croissants_tolerance),
        "non_croissants": non_croissants,
        "non_croissants_tolerance": non_croissants_tolerance,
        "ecart_sexe_profil": profils["femme"]["age_profil_normal"]
                             - profils["homme"]["age_profil_normal"],
    }


def main():
    par_fold = {nom: [] for nom in MODELES}
    for num_fold in range(1, NOMBRE_FOLDS + 1):
        print(f"\n=== Fold {num_fold}/{NOMBRE_FOLDS} ===")
        predicteurs = charger_predicteurs_fold(num_fold)
        predicteurs["tabpfn"] = charger_tabpfn_fold(num_fold)

        effets = {nom: {} for nom in MODELES}
        profils = {nom: {} for nom in MODELES}
        for sexe, est_femme in SEXES.items():
            print(f"--- {sexe} ---")
            resultats_effets = mesurer_effet_biomarqueurs(predicteurs, est_femme)
            resultats_profils = tester_profils(predicteurs, est_femme)
            for nom in MODELES:
                effets[nom][sexe] = resultats_effets[nom]
                profils[nom][sexe] = resultats_profils[nom]
        for nom in MODELES:
            par_fold[nom].append(resumer_fold(effets[nom], profils[nom]))

    with open(CHEMIN_FINAL) as fichier:
        final = json.load(fichier)

    resume = {}
    print("\n" + "-" * 92)
    print(f"{'modele':15s} {'age croissant /18 (5 folds)':>30s} {'avec tolerance':>18s}"
          f" {'ecart F-H profil (5 folds)':>30s}")
    for nom in MODELES:
        folds = par_fold[nom]
        ecarts = [f["ecart_sexe_profil"] for f in folds]
        defauts = {}
        for f in folds:
            for defaut in f["non_croissants_tolerance"]:
                defauts[defaut] = defauts.get(defaut, 0) + 1
        ecart_final = (final["profils"]["femme"][nom]["age_profil_normal"]
                       - final["profils"]["homme"][nom]["age_profil_normal"])
        resume[nom] = {
            "croissants_par_fold": [f["croissants"] for f in folds],
            "croissants_tolerance_par_fold": [f["croissants_tolerance"] for f in folds],
            "defauts_tolerance_nb_folds": dict(sorted(defauts.items(), key=lambda d: -d[1])),
            "ecart_sexe_profil_par_fold": ecarts,
            "ecart_sexe_profil_modele_final": ecart_final,
            "par_fold": folds,
        }
        print(f"{nom:15s} {str(resume[nom]['croissants_par_fold']):>30s}"
              f" {str(resume[nom]['croissants_tolerance_par_fold']):>18s}"
              f" {', '.join(f'{e:+.1f}' for e in ecarts):>30s}")

    print(f"\nDefauts (creux > {TOLERANCE} an) et nombre de folds ou ils apparaissent :")
    for nom in MODELES:
        print(f"  {nom:15s} | {resume[nom]['defauts_tolerance_nb_folds'] or 'aucun'}")
    print("\nEcart femme - homme sur le profil de reference, modele final :")
    for nom in MODELES:
        print(f"  {nom:15s} | {resume[nom]['ecart_sexe_profil_modele_final']:+.1f} an")

    with open(CHEMIN_SORTIE, "w") as fichier:
        json.dump({"tolerance_ans": TOLERANCE, "modeles": resume}, fichier, indent=2)
    print(f"\nResultats dans {CHEMIN_SORTIE}")


if __name__ == "__main__":
    main()