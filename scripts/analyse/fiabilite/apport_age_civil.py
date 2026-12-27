"""L'age biologique apporte-t-il une information de plus que l'age civil ?

Deux verifications, sur NHANES III hors fold puis sur le test NHANES IV :

1. Reference age + sexe : une logistique qui ne connait que l'age civil et le sexe
   (construire_reference_age_sexe, entrainee sur la partie entrainement de chaque fold,
   puis sur tout NHANES III pour le test). Si les biomarqueurs servent, les 4 modeles
   doivent faire mieux qu'elle en AUC et en Brier. Bootstrap apparie : ecart de chaque
   modele a la reference, avec son intervalle a 95 %.
2. Acceleration = age biologique - age civil (bilan complet). Dans chaque decennie d'age
   civil, les personnes sont coupees en trois tiers selon leur acceleration. Si l'age
   biologique a un sens, le taux de deces observe doit monter du tiers "plus jeune que
   son age" au tiers "plus vieux que son age", a age civil comparable.
3. Echelle de l'age : une logistique deces ~ age civil + sexe + acceleration donne le
   poids d'une annee d'acceleration et celui d'une annee d'age civil. Leur rapport
   vaut 1 si une annee d'age biologique "en trop" pese autant qu'une vraie annee :
   l'age est alors a la bonne echelle. En dessous de 1, les ecarts d'age affiches
   sont trop grands (l'age exagere) ; au-dessus, trop petits. Intervalle bootstrap.

Les probabilites des modeles viennent de results/fiabilite/folds_cv.npz (hors fold) et
de results/fiabilite/probas_vs_manquants.npz (test). Seule la reference est entrainee.

    python -m scripts.analyse.fiabilite.apport_age_civil
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).parents[3]))
from scripts.analyse.fiabilite.analyser_fiabilite import (
    CHEMIN_TEST, CHEMIN_TRAIN, GRAINE, MODELES, charger, construire_reference_age_sexe,
)
from scripts.analyse.fiabilite.analyser_folds_cv import NOMBRE_FOLDS
from src.evaluation import ece
from src.prediction.imputation import ages_depuis_risques

DOSSIER = Path("results/fiabilite")
CHEMIN_SORTIE = DOSSIER / "apport_age_civil.json"
REFERENCE = "age_sexe"
DECENNIES = ((20, 30), (30, 40), (40, 50), (50, 60), (60, 70), (70, 80), (80, 91))
TIERS = ("plus jeune que son age", "milieu", "plus vieux que son age")
NB_BOOTSTRAP = 2000
NB_BOOTSTRAP_ECHELLE = 500   # une regression par tirage : plus lent


def probas_cohortes():
    """Probabilites des 4 modeles et de la reference age + sexe, bilan complet.

    Returns
    -------
    dict
        nom de cohorte -> {"age", "y", "probas": {nom: (n,)}}.
    """
    X3, y3 = charger(CHEMIN_TRAIN)
    X4, y4 = charger(CHEMIN_TEST)
    hors_fold = np.load(DOSSIER / "folds_cv.npz")
    test = np.load(DOSSIER / "probas_vs_manquants.npz")
    if not np.array_equal(test["y"], y4):
        raise ValueError("probas_vs_manquants.npz ne correspond pas a test.csv")

    # reference hors fold : memes folds que les modeles (meme decoupage, meme graine)
    reference_oof = np.zeros(len(X3))
    kfold = StratifiedKFold(n_splits=NOMBRE_FOLDS, shuffle=True, random_state=GRAINE)
    for idx_tr, idx_val in kfold.split(X3, y3):
        predire = construire_reference_age_sexe(X3[idx_tr], y3[idx_tr])
        reference_oof[idx_val] = predire(X3[idx_val], None)
    reference_test = construire_reference_age_sexe(X3, y3)(X4, None)

    return {
        "nhanes3_hors_fold": {"age": X3[:, 0], "femme": X3[:, 1], "y": y3, "probas": {
            REFERENCE: reference_oof, **{nom: hors_fold[f"probas_oof_{nom}"][0] for nom in MODELES}}},
        "nhanes4_test": {"age": X4[:, 0], "femme": X4[:, 1], "y": y4, "probas": {
            REFERENCE: reference_test, **{nom: test[f"probas_{nom}"][0, 0] for nom in MODELES}}},
    }


def metriques(y, probas):
    """AUC, Brier et ECE (10 tranches)."""
    return np.array([roc_auc_score(y, probas), np.mean((probas - y) ** 2), ece(y, probas, n_bins=10)])


def comparer_a_la_reference(y, probas, generateur):
    """Metriques de chaque modele et ecart a la reference age + sexe (bootstrap apparie)."""
    toutes = np.arange(len(y))
    resultats = {nom: dict(zip(("auc", "brier", "ece"), map(float, metriques(y, p[toutes]))))
                 for nom, p in probas.items()}
    ecarts = {nom: np.zeros((NB_BOOTSTRAP, 3)) for nom in MODELES}
    for b in range(NB_BOOTSTRAP):
        indices = generateur.integers(0, len(y), size=len(y))
        reference = metriques(y[indices], probas[REFERENCE][indices])
        for nom in MODELES:
            ecarts[nom][b] = metriques(y[indices], probas[nom][indices]) - reference
    for nom in MODELES:
        resultats[nom]["ecart_a_age_sexe"] = {
            m: {"ic_bas": float(np.percentile(ecarts[nom][:, j], 2.5)),
                "ic_haut": float(np.percentile(ecarts[nom][:, j], 97.5))}
            for j, m in enumerate(("auc", "brier", "ece"))}
    return resultats


def deces_par_tiers(age, y, probas):
    """Taux de deces observe par tiers d'acceleration, a decennie d'age civil egale.

    Les tiers sont calcules dans chaque decennie, puis les decennies sont regroupees.

    Returns
    -------
    dict
        tiers -> {"n", "deces", "taux", "acceleration_moyenne"}.
    """
    acceleration = ages_depuis_risques(probas) - age
    tiers_de = np.full(len(age), -1)
    for bas, haut in DECENNIES:
        dedans = np.where((age >= bas) & (age < haut))[0]
        bornes = np.percentile(acceleration[dedans], [100 / 3, 200 / 3])
        tiers_de[dedans] = np.searchsorted(bornes, acceleration[dedans], side="right")
    resultats = {}
    for i, nom in enumerate(TIERS):
        groupe = tiers_de == i
        resultats[nom] = {"n": int(groupe.sum()), "deces": int(y[groupe].sum()),
                          "taux": float(y[groupe].mean()),
                          "acceleration_moyenne": float(acceleration[groupe].mean())}
    resultats["rapport_plus_vieux_plus_jeune"] = (resultats[TIERS[2]]["taux"]
                                                  / resultats[TIERS[0]]["taux"])
    return resultats


def rapport_echelle(age, femme, y, acceleration):
    """Poids d'une annee d'acceleration divise par le poids d'une annee d'age civil."""
    X = np.column_stack([age, femme, acceleration])
    modele = LogisticRegression(C=np.inf, max_iter=1000)   # C infini = sans penalite
    coefficients = modele.fit(X, y).coef_[0]
    return coefficients[2] / coefficients[0]


def echelle_age(age, femme, y, probas, generateur):
    """Rapport d'echelle de l'age biologique et son intervalle bootstrap a 95 %."""
    acceleration = ages_depuis_risques(probas) - age
    tirages = []
    for _ in range(NB_BOOTSTRAP_ECHELLE):
        i = generateur.integers(0, len(y), size=len(y))
        tirages.append(rapport_echelle(age[i], femme[i], y[i], acceleration[i]))
    return {"rapport": float(rapport_echelle(age, femme, y, acceleration)),
            "ic_bas": float(np.percentile(tirages, 2.5)),
            "ic_haut": float(np.percentile(tirages, 97.5))}


def afficher(nom_cohorte, resultats):
    print(f"\n=== {nom_cohorte} : bilan complet contre age + sexe seuls ===")
    print(f"  {'modele':15s} {'AUC':>7s}  {'Brier':>7s}  {'ECE':>7s}")
    for nom, r in resultats["metriques"].items():
        cellules = []
        for m in ("auc", "brier", "ece"):
            texte = f"{r[m]:7.4f}"
            if nom != REFERENCE:
                ic = r["ecart_a_age_sexe"][m]
                texte += "*" if not (ic["ic_bas"] <= 0 <= ic["ic_haut"]) else " "
            else:
                texte += " "
            cellules.append(texte)
        print(f"  {nom:15s} " + " ".join(cellules))

    print(f"\n  Taux de deces observe par tiers d'acceleration (age biologique - age civil),"
          f" a decennie d'age civil egale")
    print(f"  {'modele':15s} " + "  ".join(f"{t:>24s}" for t in TIERS) + "  rapport")
    for nom, r in resultats["tiers"].items():
        cellules = [f"{r[t]['taux']:6.1%} ({r[t]['acceleration_moyenne']:+5.1f} an)" for t in TIERS]
        print(f"  {nom:15s} " + "  ".join(f"{c:>24s}" for c in cellules)
              + f"  x{r['rapport_plus_vieux_plus_jeune']:.1f}")

    print("\n  Echelle de l'age : poids d'une annee d'acceleration / poids d'une annee d'age civil"
          " (1 = bonne echelle)")
    for nom, r in resultats["echelle"].items():
        print(f"  {nom:15s} {r['rapport']:.2f}  [{r['ic_bas']:.2f} ; {r['ic_haut']:.2f}]")


def main():
    generateur = np.random.default_rng(GRAINE)
    tous = {"reference": "logistique age + sexe", "nb_bootstrap": NB_BOOTSTRAP}
    for nom_cohorte, c in probas_cohortes().items():
        tous[nom_cohorte] = {
            "metriques": comparer_a_la_reference(c["y"], c["probas"], generateur),
            "tiers": {nom: deces_par_tiers(c["age"], c["y"], c["probas"][nom]) for nom in MODELES},
            "echelle": {nom: echelle_age(c["age"], c["femme"], c["y"], c["probas"][nom], generateur)
                        for nom in MODELES},
        }
        afficher(nom_cohorte, tous[nom_cohorte])
    with open(CHEMIN_SORTIE, "w") as fichier:
        json.dump(tous, fichier, indent=2, ensure_ascii=False)
    print("\nLecture : * = ecart reel avec la logistique age + sexe (intervalle a 95 % sans 0).")
    print("  rapport = taux de deces du tiers le plus vieux / tiers le plus jeune.")
    print("  echelle < 1 : les ecarts d'age affiches sont trop grands ; > 1 : trop petits.")
    print(f"Resultats dans {CHEMIN_SORTIE}")


if __name__ == "__main__":
    main()