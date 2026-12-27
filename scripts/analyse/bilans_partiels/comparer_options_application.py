"""Bilans partiels : options possibles pour l'application, comparees sur les memes personnes.

Chaque modele rapide (logistique, MLP, FT-Transformer) avec chaque approche :
    - seul : le modele recoit le bilan partiel et son masque, sans base de voisins
      a embarquer dans l'application ;
    - + imputation : le bilan est complete par les plus proches voisins
      (src/prediction/imputation.py), on moyenne les ages.
Les deux options candidates pour l'application sont "logistique + imputation"
(reference) et "FT seul" ; les quatre autres separent l'effet du modele de celui de
l'approche. TabPFN n'y est pas : son imputation demande 10 predictions par personne,
elle n'a ete faite que sur un echantillon de 2 000 personnes (etude tabpfn de
analyser_imputation.py, sans predictions par personne).

Pour chaque scenario realiste (analyser_scenarios.py) :
    - Brier et ECE du risque, compares aux deces observes ;
    - decalage absolu moyen : ecart entre l'age du bilan partiel et l'age du bilan
      complet de la meme personne, avec le meme modele ;
    - decalage relatif : ce decalage divise par l'ecart-type de (age biologique - age
      civil) du modele sur bilan complet. Un modele dont les ages varient peu d'une
      personne a l'autre a mecaniquement de petits decalages : le decalage relatif
      compare les options a dispersion egale.
Bootstrap apparie (memes personnes pour toutes les options) : ecart de chaque option
a la reference, avec son intervalle a 95 %.

Aucun modele n'est relance : les predictions viennent de
results/bilans_partiels/predictions_imputation.npz (analyser_imputation.py, etude
principale). Fait sur NHANES III hors fold puis sur le test NHANES IV.

    python -m scripts.analyse.bilans_partiels.comparer_options_application
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[3]))
from scripts.analyse.fiabilite.analyser_fiabilite import CHEMIN_TEST, CHEMIN_TRAIN, charger
from scripts.analyse.bilans_partiels.analyser_scenarios import SCENARIOS
from src.evaluation import ece

CHEMIN_PREDICTIONS = Path("results/bilans_partiels/predictions_imputation.npz")
CHEMIN_SORTIE = Path("results/bilans_partiels/options_application.json")
OPTIONS = {   # nom affiche -> (modele, approche)
    "logistique + imputation": ("logistique", "imputation"),
    "logistique seule": ("logistique", "directe"),
    "MLP + imputation": ("mlp", "imputation"),
    "MLP seul": ("mlp", "directe"),
    "FT + imputation": ("ft_transformer", "imputation"),
    "FT seul": ("ft_transformer", "directe"),
}
REFERENCE = "logistique + imputation"
METRIQUES = ("brier", "ece", "decalage_absolu", "decalage_relatif")
NB_BOOTSTRAP = 2000
GRAINE = 42


def lire_option(predictions, cohorte, scenario, modele, approche, age_civil):
    """Risque et age du bilan partiel, age du bilan complet et dispersion, pour une option."""
    debut = f"{cohorte}__{modele}"
    age_complet = predictions[f"{debut}__complet__age"]
    return {"risque": predictions[f"{debut}__{scenario}__{approche}__risque"],
            "age": predictions[f"{debut}__{scenario}__{approche}__age"],
            "age_complet": age_complet,
            "dispersion": float(np.std(age_complet - age_civil))}


def calculer(y, option, indices):
    """Brier, ECE (10 tranches), decalage absolu et relatif sur les personnes `indices`."""
    risque = option["risque"][indices]
    decalage_absolu = np.mean(np.abs(option["age"][indices] - option["age_complet"][indices]))
    return np.array([np.mean((risque - y[indices]) ** 2),
                     ece(y[indices], risque, n_bins=10),
                     decalage_absolu,
                     decalage_absolu / option["dispersion"]])


def comparer_scenario(y, options, generateur):
    """Metriques de chaque option et ecarts a la reference (bootstrap apparie)."""
    toutes = np.arange(len(y))
    resultats = {nom: dict(zip(METRIQUES, map(float, calculer(y, opt, toutes))))
                 for nom, opt in options.items()}
    ecarts = {nom: np.zeros((NB_BOOTSTRAP, len(METRIQUES))) for nom in options if nom != REFERENCE}
    for b in range(NB_BOOTSTRAP):
        indices = generateur.integers(0, len(y), size=len(y))
        reference = calculer(y, options[REFERENCE], indices)
        for nom in ecarts:
            ecarts[nom][b] = calculer(y, options[nom], indices) - reference
    for nom, e in ecarts.items():
        resultats[nom]["ecart_a_la_reference"] = {
            m: {"ic_bas": float(np.percentile(e[:, j], 2.5)), "ic_haut": float(np.percentile(e[:, j], 97.5)),
                "part_reference_meilleure": float(np.mean(e[:, j] > 0))}
            for j, m in enumerate(METRIQUES)}
    return resultats


def afficher(nom_cohorte, resultats):
    print(f"\n=== {nom_cohorte} ===")
    print(f"  {'scenario':22s} {'option':24s} {'Brier':>7s}  {'ECE':>7s}  {'decalage':>9s}  {'relatif':>7s}")
    for scenario, par_option in resultats.items():
        for nom, r in par_option.items():
            cellules = []
            for m, format_ in (("brier", "{:7.4f}"), ("ece", "{:7.4f}"), ("decalage_absolu", "{:6.2f} an"),
                               ("decalage_relatif", "{:7.2f}")):
                texte = format_.format(r[m])
                if nom != REFERENCE:
                    ic = r["ecart_a_la_reference"][m]
                    texte += "*" if not (ic["ic_bas"] <= 0 <= ic["ic_haut"]) else " "
                else:
                    texte += " "
                cellules.append(texte)
            print(f"  {scenario:22s} {nom:24s} " + " ".join(cellules))


def main():
    predictions = np.load(CHEMIN_PREDICTIONS)
    X3, y3 = charger(CHEMIN_TRAIN)
    X4, y4 = charger(CHEMIN_TEST)
    cohortes = {}
    for nom_cohorte, X, y in (("nhanes3_hors_fold", X3, y3), ("nhanes4_test", X4, y4)):
        indices = predictions[f"{nom_cohorte}__indices"]   # ordre des predictions
        cohortes[nom_cohorte] = (y[indices], X[indices, 0])
    generateur = np.random.default_rng(GRAINE)

    tous = {"reference": REFERENCE, "nb_bootstrap": NB_BOOTSTRAP}
    for nom_cohorte, (y, age_civil) in cohortes.items():
        tous[nom_cohorte] = {}
        for scenario in SCENARIOS:
            options = {nom: lire_option(predictions, nom_cohorte, scenario, modele, approche, age_civil)
                       for nom, (modele, approche) in OPTIONS.items()}
            tous[nom_cohorte][scenario] = comparer_scenario(y, options, generateur)
        afficher(nom_cohorte, tous[nom_cohorte])

    with open(CHEMIN_SORTIE, "w") as fichier:
        json.dump(tous, fichier, indent=2, ensure_ascii=False)
    print(f"\nLecture : plus bas = mieux pour toutes les colonnes ; * = ecart reel avec "
          f"« {REFERENCE} » (intervalle a 95 % sans 0).")
    print(f"Resultats dans {CHEMIN_SORTIE}")


if __name__ == "__main__":
    main()