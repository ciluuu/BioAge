"""Entraine TabPFN sur NHANES III et evalue sur NHANES IV.

TabPFN n'apprend pas de poids sur nos donnees : il garde un 'contexte'
(des exemples avec leur cible) et s'en sert a chaque prediction. Pour qu'il
voie des biomarqueurs manquants, comme les 3 autres modeles pendant leur
entrainement, le contexte est tire du meme jeu augmente (complet + 3 copies
masquees, NaN pour les manquants). Contexte limite a 5000 lignes.
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score
from tabpfn import TabPFNClassifier

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.evaluation import ece
from src.tabpfn.tabpfn import construire_contexte

CHEMIN_MODELES = Path("models")
CHEMIN_SORTIE = Path("results/tabpfn")
CHEMIN_MODELES.mkdir(exist_ok=True)
CHEMIN_SORTIE.mkdir(parents=True, exist_ok=True)

GRAINE = 42
BIOMARQUEURS = [
    "albumine_g_L", "creatinine_umol_L", "glucose_mmol_L",
    "crp_mg_L", "lymphocytes_pct", "vgm_fL",
    "idr_pct", "pal_U_L", "leucocytes_1000_uL",
]


def charger_donnees():
    """Charge train/test, applique log1p sur la CRP, renvoie X (n,11) et y."""
    train = pd.read_csv("data/processed/train.csv")
    test = pd.read_csv("data/processed/test.csv")
    train["crp_mg_L"] = np.log1p(train["crp_mg_L"])
    test["crp_mg_L"] = np.log1p(test["crp_mg_L"])
    colonnes = ["age", "est_femme"] + BIOMARQUEURS
    X_train = train[colonnes].values.astype(np.float32)
    y_train = train["deces_10_ans"].values.astype(np.float32)
    X_test = test[colonnes].values.astype(np.float32)
    y_test = test["deces_10_ans"].values.astype(np.float32)
    return X_train, y_train, X_test, y_test


def entrainer_et_evaluer(X_train, y_train, X_test, y_test):
    """Construit le contexte augmente, 'entraine' TabPFN, evalue sur le test complet."""
    X_contexte, y_contexte = construire_contexte(X_train, y_train, graine=GRAINE)
    part_masquee = np.isnan(X_contexte).any(axis=1).mean()
    print(f"Contexte : {len(X_contexte)} lignes, "
          f"{part_masquee:.0%} avec au moins un biomarqueur manquant")

    modele = TabPFNClassifier(device="cpu", ignore_pretraining_limits=True)
    modele.fit(X_contexte, y_contexte)

    probas = modele.predict_proba(X_test)[:, 1]
    metriques = {
        "auc": float(roc_auc_score(y_test, probas)),
        "brier": float(brier_score_loss(y_test, probas)),
        "ece": float(ece(y_test, probas, n_bins=10)),
    }
    return modele, metriques


def main():
    X_train, y_train, X_test, y_test = charger_donnees()
    print(f"Train complet : {len(y_train)} | Test : {len(y_test)}")

    modele, metriques = entrainer_et_evaluer(X_train, y_train, X_test, y_test)
    print("\nResultats TabPFN sur le test NHANES IV :")
    print(f"  AUC={metriques['auc']:.4f}  Brier={metriques['brier']:.4f}  ECE={metriques['ece']:.4f}")

    joblib.dump(modele, CHEMIN_MODELES / "tabpfn.pkl")
    with open(CHEMIN_SORTIE / "metriques.json", "w") as fichier:
        json.dump(metriques, fichier, indent=2)
    print(f"\nModele dans {CHEMIN_MODELES}/tabpfn.pkl · metriques dans {CHEMIN_SORTIE}/metriques.json")


if __name__ == "__main__":
    main()