"""Analyses avec les modeles sauvegardes par les 5 folds de CV.

1. Calibration sous masquage sans changement de cohorte : chaque modele de fold
   predit son propre fold de validation (NHANES III, personnes jamais vues),
   masque de 0 a 7 biomarqueurs. Masquer au hasard ne change pas le taux de
   deces : un modele correct garde donc un risque moyen stable.
2. Stabilite de chaque prediction : les 5 modeles de fold d'une architecture
   predisent le test NHANES IV ; l'ecart-type de leurs 5 ages mesure la
   stabilite du modele face aux donnees d'entrainement.

Les memes masques servent pour les 4 modeles. Resultats dans results/fiabilite/
(folds_cv.json, folds_cv.npz). Les figures sont tracees par
scripts/analyse/tracer_figures_manquants.py, a partir de folds_cv.json.
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from pytorch_tabular import TabularModel
from sklearn.model_selection import StratifiedKFold
from tabpfn import TabPFNClassifier

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from scripts.analyse.analyser_fiabilite import (
    CHEMIN_TEST, CHEMIN_TRAIN, GRAINE, NIVEAUX_MANQUANTS,
    ages_depuis_risques, calculer_metriques, charger, tirer_masques_fixes,
)
from src.mlp.mlp import charger_modele as charger_modele_mlp
from src.prediction.prediction_lot import (
    predire_lot_ft, predire_lot_logistique, predire_lot_mlp, predire_lot_tabpfn,
)

DOSSIER_FOLDS = Path("models/cv_folds")
CHEMIN_SORTIE = Path("results/fiabilite")
NOMBRE_FOLDS = 5
NIVEAUX_INCERTITUDE = [0, 7]       # test complet, puis 2 biomarqueurs seulement
MODELES = ("logistique", "mlp", "ft_transformer", "tabpfn")


def charger_predicteurs_fold(num_fold):
    """Les 4 modeles du fold, chacun sous forme de fonction (X, presents) -> probas."""
    donnees_log = joblib.load(DOSSIER_FOLDS / f"logistique_fold_{num_fold}.pkl")
    donnees_mlp = charger_modele_mlp(DOSSIER_FOLDS / f"mlp_fold_{num_fold}.pt")
    modele_ft = TabularModel.load_model(str(DOSSIER_FOLDS / f"ft_transformer_fold_{num_fold}"))
    moyennes_ft = pd.read_json(str(DOSSIER_FOLDS / f"ft_transformer_fold_{num_fold}_moyennes.json"),
                               typ="series")
    contexte = np.load(DOSSIER_FOLDS / f"tabpfn_fold_{num_fold}.npz")
    modele_tabpfn = TabPFNClassifier(device="cpu", ignore_pretraining_limits=True)
    modele_tabpfn.fit(contexte["X"], contexte["y"])
    return {
        "logistique": lambda X, p: predire_lot_logistique(X, p, donnees=donnees_log),
        "mlp": lambda X, p: predire_lot_mlp(donnees_mlp, X, p),
        "ft_transformer": lambda X, p: predire_lot_ft(modele_ft, X, p, moyennes_ft),
        "tabpfn": lambda X, p: predire_lot_tabpfn(modele_tabpfn, X, p),
    }


def resumer_calibration(probas_oof, y):
    """Risque moyen, AUC, Brier et ECE des predictions hors fold, par niveau de masquage."""
    resultats = {}
    for nom in MODELES:
        resultats[nom] = {"risque_moyen": [], "auc": [], "brier": [], "ece": []}
        for i in range(len(NIVEAUX_MANQUANTS)):
            probas = probas_oof[nom][i]
            metriques = calculer_metriques(y, probas)
            resultats[nom]["risque_moyen"].append(float(probas.mean()))
            for cle in ("auc", "brier", "ece"):
                resultats[nom][cle].append(metriques[cle])
    return resultats


def resumer_incertitude(ages_test):
    """Ecart-type des ages entre les 5 modeles de fold, resume sur les personnes du test."""
    resultats = {}
    for nom in MODELES:
        resultats[nom] = {}
        for i, k in enumerate(NIVEAUX_INCERTITUDE):
            ecarts = ages_test[nom][i].std(axis=0)          # un ecart-type par personne
            resultats[nom][f"{k}_manquants"] = {
                "ecart_type_median": float(np.median(ecarts)),
                "ecart_type_moyen": float(ecarts.mean()),
                "ecart_type_p90": float(np.percentile(ecarts, 90)),
            }
    return resultats


def main():
    CHEMIN_SORTIE.mkdir(parents=True, exist_ok=True)
    X_train, y_train = charger(CHEMIN_TRAIN)
    X_test, _ = charger(CHEMIN_TEST)

    # Memes folds que les scripts de CV (meme decoupage, meme graine)
    kfold = StratifiedKFold(n_splits=NOMBRE_FOLDS, shuffle=True, random_state=GRAINE)
    folds = list(kfold.split(X_train, y_train))

    probas_oof = {nom: np.zeros((len(NIVEAUX_MANQUANTS), len(X_train)), dtype=np.float32)
                  for nom in MODELES}
    ages_test = {nom: np.zeros((len(NIVEAUX_INCERTITUDE), NOMBRE_FOLDS, len(X_test)))
                 for nom in MODELES}
    masques_test = {k: tirer_masques_fixes(len(X_test), k, graine=GRAINE)
                    for k in NIVEAUX_INCERTITUDE}

    for num_fold, (_, idx_val) in enumerate(folds, start=1):
        print(f"\n=== Fold {num_fold}/{NOMBRE_FOLDS} ===")
        predicteurs = charger_predicteurs_fold(num_fold)
        X_val = X_train[idx_val]

        for i, k in enumerate(NIVEAUX_MANQUANTS):
            presents = tirer_masques_fixes(len(X_val), k, graine=GRAINE + 100 * num_fold + k)
            for nom, predire_lot in predicteurs.items():
                probas_oof[nom][i, idx_val] = predire_lot(X_val, presents)
            print(f"  validation, {k} manquant(s) : fait")

        for i, k in enumerate(NIVEAUX_INCERTITUDE):
            for nom, predire_lot in predicteurs.items():
                ages_test[nom][i, num_fold - 1] = ages_depuis_risques(
                    predire_lot(X_test, masques_test[k])
                )
            print(f"  test, {k} manquant(s) : fait")

    calibration = resumer_calibration(probas_oof, y_train)
    incertitude = resumer_incertitude(ages_test)
    taux_observe = float(y_train.mean())

    print(f"\nCalibration hors fold dans NHANES III (taux observe {taux_observe:.4f})")
    for nom in MODELES:
        r = calibration[nom]
        print(f"  {nom:15s} | risque moyen {r['risque_moyen'][0]:.4f} -> {r['risque_moyen'][-1]:.4f}"
              f" | ECE {r['ece'][0]:.4f} -> {r['ece'][-1]:.4f}")
    print("\nStabilite (ecart-type median de l'age entre les 5 folds)")
    for nom in MODELES:
        valeurs = "  ".join(f"{k} manquants : {incertitude[nom][f'{k}_manquants']['ecart_type_median']:.2f} an"
                            for k in NIVEAUX_INCERTITUDE)
        print(f"  {nom:15s} | {valeurs}")

    with open(CHEMIN_SORTIE / "folds_cv.json", "w") as fichier:
        json.dump({"niveaux_manquants": NIVEAUX_MANQUANTS, "taux_observe_train": taux_observe,
                   "calibration_hors_fold": calibration,
                   "niveaux_incertitude": NIVEAUX_INCERTITUDE, "incertitude_test": incertitude},
                  fichier, indent=2)
    np.savez_compressed(CHEMIN_SORTIE / "folds_cv.npz",
                        **{f"probas_oof_{nom}": probas_oof[nom] for nom in MODELES},
                        **{f"ages_test_{nom}": ages_test[nom] for nom in MODELES})
    print(f"\nResultats dans {CHEMIN_SORTIE}/ (folds_cv.json, folds_cv.npz)")
    print("Figures : python -m scripts.analyse.tracer_figures_manquants")


if __name__ == "__main__":
    main()