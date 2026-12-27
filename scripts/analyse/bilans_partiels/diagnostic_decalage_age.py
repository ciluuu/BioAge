"""D'ou vient le decalage d'age des bilans incomplets ?

Sur le test, la logistique et le MLP vieillissent les bilans incomplets (jusqu'a
+4.7 ans) alors que leur risque moyen reste juste sur NHANES III. Deux causes
possibles :
    - le changement de cohorte NHANES III -> NHANES IV : le decalage n'existe
      alors que sur le test ;
    - la conversion en age : l'age depend du logarithme du risque. Un modele
      calibre qui perd de l'information resserre ses risques autour de leur
      moyenne ; la moyenne du risque est conservee, mais pas celle de son
      logarithme (inegalite de Jensen). Le decalage existe alors aussi sur
      NHANES III, hors fold.
On compare donc le decalage sur NHANES III (hors fold) et sur le test, en moyenne,
en mediane et par tranche d'age. TabPFN est exclu : son biais au masquage est deja
connu, et le recalculer prendrait environ 2 h.
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).parents[3]))
from scripts.analyse.fiabilite.analyser_fiabilite import (
    CHEMIN_TEST, CHEMIN_TRAIN, GRAINE, ages_depuis_risques, charger,
    charger_predicteurs_finaux,
)
from scripts.analyse.fiabilite.analyser_folds_cv import NOMBRE_FOLDS, charger_predicteurs_fold
from scripts.analyse.bilans_partiels.analyser_scenarios import SCENARIOS, presents_scenario

MODELES_ETUDIES = ("logistique", "mlp", "ft_transformer")
TRANCHES_AGE = ((20, 40), (40, 60), (60, 91))
CHEMIN_SORTIE = Path("results/bilans_partiels/diagnostic_decalage_age.json")


def predire_scenarios(predicteurs, X):
    """Probas du bilan complet et de chaque scenario, pour chaque modele etudie."""
    complet = np.ones((len(X), 9), dtype=np.float32)
    probas = {}
    for nom in MODELES_ETUDIES:
        probas[nom] = {"complet": predicteurs[nom](X, complet)}
        for scenario, biomarqueurs in SCENARIOS.items():
            probas[nom][scenario] = predicteurs[nom](X, presents_scenario(len(X), biomarqueurs))
    return probas


def probas_hors_fold_nhanes3(X, y):
    """Predictions hors fold sur NHANES III, avec les modeles de fold."""
    probas = {nom: {s: np.zeros(len(X)) for s in ["complet", *SCENARIOS]}
              for nom in MODELES_ETUDIES}
    kfold = StratifiedKFold(n_splits=NOMBRE_FOLDS, shuffle=True, random_state=GRAINE)
    for num_fold, (_, idx_val) in enumerate(kfold.split(X, y), start=1):
        probas_fold = predire_scenarios(charger_predicteurs_fold(num_fold), X[idx_val])
        for nom in MODELES_ETUDIES:
            for scenario, valeurs in probas_fold[nom].items():
                probas[nom][scenario][idx_val] = valeurs
        print(f"  NHANES III | fold {num_fold}/{NOMBRE_FOLDS} : fait")
    return probas


def resumer_decalage(age_reel, probas):
    """Decalage d'age (scenario - complet) : moyenne, mediane, par tranche d'age."""
    ages_complet = ages_depuis_risques(probas["complet"])
    resultats = {}
    for scenario in SCENARIOS:
        ecart = ages_depuis_risques(probas[scenario]) - ages_complet
        resultats[scenario] = {
            "moyenne": float(ecart.mean()),
            "mediane": float(np.median(ecart)),
            "rapport_risque_moyen": float(probas[scenario].mean() / probas["complet"].mean()),
            "par_tranche": {f"{bas}-{haut - 1}": float(ecart[(age_reel >= bas) & (age_reel < haut)].mean())
                            for bas, haut in TRANCHES_AGE},
        }
    return resultats


def afficher(titre, resultats):
    print(f"\n=== {titre} ===")
    tranches = [f"{bas}-{haut - 1}" for bas, haut in TRANCHES_AGE]
    print(f"  {'modele':15s} {'scenario':24s} {'moyenne':>8s} {'mediane':>8s} {'risque':>7s}  "
          + "  ".join(f"{t:>6s}" for t in tranches))
    for nom in MODELES_ETUDIES:
        for scenario, r in resultats[nom].items():
            print(f"  {nom:15s} {scenario:24s} {r['moyenne']:+8.1f} {r['mediane']:+8.1f}"
                  f" {r['rapport_risque_moyen']:7.2f}  "
                  + "  ".join(f"{r['par_tranche'][t]:+6.1f}" for t in tranches))


def main():
    X3, y3 = charger(CHEMIN_TRAIN)
    probas3 = probas_hors_fold_nhanes3(X3, y3)
    nhanes3 = {nom: resumer_decalage(X3[:, 0], probas3[nom]) for nom in MODELES_ETUDIES}

    X4, _ = charger(CHEMIN_TEST)
    probas4 = predire_scenarios(charger_predicteurs_finaux(sans=("tabpfn",)), X4)
    test = {nom: resumer_decalage(X4[:, 0], probas4[nom]) for nom in MODELES_ETUDIES}

    afficher("NHANES III, hors fold (decalage en annees ; risque = rapport scenario / complet)", nhanes3)
    afficher("Test NHANES IV", test)

    with open(CHEMIN_SORTIE, "w") as fichier:
        json.dump({"scenarios": SCENARIOS, "nhanes3": nhanes3, "test": test}, fichier, indent=2)
    print(f"\nResultats dans {CHEMIN_SORTIE}")


if __name__ == "__main__":
    main()