"""Robustesse des 4 modeles a des bilans sanguins realistes.

Nos autres analyses retirent les biomarqueurs au hasard. Dans la vraie vie, ils
viennent par bilans : une numeration formule sanguine (NFS) donne d'un coup les
leucocytes, les lymphocytes, le VGM et l'IDR ; la biochimie donne la creatinine,
le glucose, l'albumine et les PAL ; la CRP est prescrite a part. On evalue donc
les 4 modeles sur quelques scenarios fixes (SCENARIOS), avec :
    - le test NHANES IV et les modeles finaux ;
    - NHANES III, predictions hors fold, avec les modeles de fold (sans changement
      de cohorte, comme analyser_folds_cv.py).
Metriques : AUC, Brier, ECE, risque moyen, et decalage moyen de l'age predit par
rapport au bilan complet (sur le test).

Le bilan complet n'est pas recalcule : ses predictions sont relues dans
probas_vs_manquants.npz (test) et folds_cv.npz (NHANES III), ce qui evite environ
45 min de TabPFN. Securite : pour la logistique, le MLP et le FT (rapides), on
recalcule le bilan complet et on verifie qu'il est identique aux predictions relues.
Si un modele a ete reentraine depuis, le script s'arrete.
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).parents[3]))
from scripts.analyse.coherence.analyser_coherence_folds import charger_tabpfn_fold
from scripts.analyse.fiabilite.analyser_fiabilite import (
    CHEMIN_TEST, CHEMIN_TRAIN, DESCRIPTION_MODELES, GRAINE, MODELES,
    ages_depuis_risques, calculer_metriques, charger, charger_predicteurs_finaux,
)
from scripts.analyse.fiabilite.analyser_folds_cv import NOMBRE_FOLDS, charger_predicteurs_fold
from src.prediction.prediction_lot import BIOMARQUEURS

DOSSIER = Path("results/fiabilite")
MODELES_VERIFIES = ("logistique", "mlp", "ft_transformer")   # rapides a recalculer
CHEMIN_SORTIE = Path("results/bilans_partiels/scenarios.json")

NFS = ["lymphocytes_pct", "vgm_fL", "idr_pct", "leucocytes_1000_uL"]
BIOCHIMIE = ["albumine_g_L", "creatinine_umol_L", "glucose_mmol_L", "pal_U_L"]
SCENARIOS = {
    "nfs_seule": NFS,
    "biochimie_seule": BIOCHIMIE,
    "nfs_creatinine_glucose": NFS + ["creatinine_umol_L", "glucose_mmol_L"],
    "sans_crp": [bio for bio in BIOMARQUEURS if bio != "crp_mg_L"],
}


def presents_scenario(n_lignes, biomarqueurs):
    """Masque (n_lignes, 9) : 1 pour les biomarqueurs du scenario, 0 sinon."""
    ligne = np.array([1.0 if bio in biomarqueurs else 0.0 for bio in BIOMARQUEURS],
                     dtype=np.float32)
    return np.tile(ligne, (n_lignes, 1))


def verifier_predictions_relues(predicteurs, X, probas_relues, ou):
    """Arrete le script si les predictions relues ne viennent plus des modeles actuels."""
    presents = np.ones((len(X), len(BIOMARQUEURS)), dtype=np.float32)
    for nom in MODELES_VERIFIES:
        if not np.allclose(predicteurs[nom](X, presents), probas_relues[nom], atol=1e-5):
            raise SystemExit(f"Predictions relues de {nom} ({ou}) differentes du modele actuel : "
                             "relancer analyser_fiabilite.py et analyser_folds_cv.py.")


def resumer(y, probas, ages_complet=None):
    """Metriques d'un scenario ; decalage d'age si les ages du bilan complet sont donnes."""
    resultat = calculer_metriques(y, probas)
    resultat["risque_moyen"] = float(probas.mean())
    if ages_complet is not None:
        resultat["decalage_age_moyen"] = float(np.mean(ages_depuis_risques(probas) - ages_complet))
    return resultat


def evaluer_test():
    """Scenarios sur le test NHANES IV, modeles finaux."""
    X, y = charger(CHEMIN_TEST)
    sauvegarde = np.load(DOSSIER / "probas_vs_manquants.npz")
    complet = {nom: sauvegarde[f"probas_{nom}"][0, 0] for nom in MODELES}
    predicteurs = charger_predicteurs_finaux()
    verifier_predictions_relues(predicteurs, X, complet, "test")

    resultats = {nom: {"complet": resumer(y, complet[nom])} for nom in MODELES}
    for nom in MODELES:
        ages_complet = ages_depuis_risques(complet[nom])
        for scenario, biomarqueurs in SCENARIOS.items():
            probas = predicteurs[nom](X, presents_scenario(len(X), biomarqueurs))
            resultats[nom][scenario] = resumer(y, probas, ages_complet)
            print(f"  test | {nom:15s} | {scenario:24s} : fait")
    return resultats, float(y.mean())


def evaluer_nhanes3():
    """Scenarios sur NHANES III, predictions hors fold des modeles de fold."""
    X, y = charger(CHEMIN_TRAIN)
    sauvegarde = np.load(DOSSIER / "folds_cv.npz")
    complet = {nom: sauvegarde[f"probas_oof_{nom}"][0] for nom in MODELES}
    probas_oof = {nom: {s: np.zeros(len(X), dtype=np.float32) for s in SCENARIOS}
                  for nom in MODELES}

    kfold = StratifiedKFold(n_splits=NOMBRE_FOLDS, shuffle=True, random_state=GRAINE)
    for num_fold, (_, idx_val) in enumerate(kfold.split(X, y), start=1):
        predicteurs = charger_predicteurs_fold(num_fold)
        verifier_predictions_relues(predicteurs, X[idx_val],
                                    {nom: complet[nom][idx_val] for nom in MODELES_VERIFIES},
                                    f"NHANES III, fold {num_fold}")
        predicteurs["tabpfn"] = charger_tabpfn_fold(num_fold)
        for nom in MODELES:
            for scenario, biomarqueurs in SCENARIOS.items():
                probas_oof[nom][scenario][idx_val] = predicteurs[nom](
                    X[idx_val], presents_scenario(len(idx_val), biomarqueurs))
        print(f"  NHANES III | fold {num_fold}/{NOMBRE_FOLDS} : fait")

    resultats = {}
    for nom in MODELES:
        resultats[nom] = {"complet": resumer(y, complet[nom])}
        for scenario in SCENARIOS:
            resultats[nom][scenario] = resumer(y, probas_oof[nom][scenario])
    return resultats, float(y.mean())


def afficher(titre, resultats, taux, avec_decalage):
    """Tableau : une ligne par modele et par scenario."""
    print(f"\n=== {titre} (taux de deces observe {taux:.3f}) ===")
    entete = f"  {'modele':15s} {'scenario':24s} {'AUC':>7s} {'Brier':>7s} {'ECE':>7s} {'risque':>7s}"
    print(entete + ("  decalage age" if avec_decalage else ""))
    for nom in MODELES:
        for scenario, r in resultats[nom].items():
            ligne = (f"  {nom:15s} {scenario:24s} {r['auc']:7.4f} {r['brier']:7.4f}"
                     f" {r['ece']:7.4f} {r['risque_moyen']:7.4f}")
            if avec_decalage and "decalage_age_moyen" in r:
                ligne += f"  {r['decalage_age_moyen']:+6.1f} ans"
            print(ligne)


def main():
    print("Scenarios sur le test NHANES IV...")
    test, taux_test = evaluer_test()
    print("\nScenarios sur NHANES III (hors fold)...")
    nhanes3, taux_nhanes3 = evaluer_nhanes3()

    afficher("Test NHANES IV", test, taux_test, avec_decalage=True)
    afficher("NHANES III, hors fold", nhanes3, taux_nhanes3, avec_decalage=False)

    with open(CHEMIN_SORTIE, "w") as fichier:
        json.dump({"modeles": DESCRIPTION_MODELES, "scenarios": SCENARIOS,
                   "taux_observe": {"test": taux_test, "nhanes3": taux_nhanes3},
                   "test": test, "nhanes3": nhanes3}, fichier, indent=2)
    print(f"\nResultats dans {CHEMIN_SORTIE}")


if __name__ == "__main__":
    main()