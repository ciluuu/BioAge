"""Essai : TabPFN avec un contexte plus grand que celui du modele final.

Le modele final (models/tabpfn.pkl) utilise 5 000 lignes de contexte, a cause
du cout de calcul sur CPU. Ici on refait la meme recette avec plus de lignes
et on compare AUC, Brier, ECE et risque moyen predit sur le test NHANES IV
complet. Le modele de l'application n'est pas modifie.

5 000 lignes = valeurs de results/tabpfn/metriques.json (modele final).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score
from tabpfn import TabPFNClassifier

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.evaluation import ece

TAILLE_CONTEXTE = 12819  # 12819 = tout le train, au-dela du domaine valide par l'article
GRAINE = 42
CHEMIN_METRIQUES_5000 = Path("results/tabpfn/metriques.json")
CHEMIN_SORTIE = Path(f"results/tabpfn/essai_contexte_{TAILLE_CONTEXTE}.json")
BIOMARQUEURS = [
    "albumine_g_L", "creatinine_umol_L", "glucose_mmol_L",
    "crp_mg_L", "lymphocytes_pct", "vgm_fL",
    "idr_pct", "pal_U_L", "leucocytes_1000_uL",
]


def charger(chemin):
    """Charge un CSV comme entrainer_tabpfn.py : 11 colonnes, CRP en log1p, float32."""
    df = pd.read_csv(chemin)
    df["crp_mg_L"] = np.log1p(df["crp_mg_L"])
    X = df[["age", "est_femme"] + BIOMARQUEURS].values.astype(np.float32)
    y = df["deces_10_ans"].values.astype(np.float32)
    return X, y


def tirer_contexte(X, y, taille, graine):
    """Tire `taille` lignes au hasard (meme procede que le modele final)."""
    if len(X) <= taille:
        return X, y
    rng = np.random.default_rng(seed=graine)
    indices = rng.choice(len(X), size=taille, replace=False)
    return X[indices], y[indices]


def main():
    X_train, y_train = charger("data/processed/train.csv")
    X_test, y_test = charger("data/processed/test.csv")
    X_contexte, y_contexte = tirer_contexte(X_train, y_train, TAILLE_CONTEXTE, GRAINE)
    print(f"Contexte : {len(X_contexte)} lignes sur {len(X_train)} | Test : {len(X_test)}")

    debut = time.time()
    modele = TabPFNClassifier(device="cpu", ignore_pretraining_limits=True)
    modele.fit(X_contexte, y_contexte)
    probas = modele.predict_proba(X_test)[:, 1]
    duree_min = (time.time() - debut) / 60

    resultats = {
        "taille_contexte": len(X_contexte),
        "auc": float(roc_auc_score(y_test, probas)),
        "brier": float(brier_score_loss(y_test, probas)),
        "ece": float(ece(y_test, probas, n_bins=10)),
        "risque_moyen_predit": float(probas.mean()),
        "taux_observe": float(y_test.mean()),
        "duree_minutes": round(duree_min, 1),
    }
    with open(CHEMIN_METRIQUES_5000) as fichier:
        ref = json.load(fichier)

    print(f"\nDuree : {duree_min:.1f} min")
    print(f"{'':12s} {'AUC':>7s} {'Brier':>7s} {'ECE':>7s}")
    print(f"{'5000 lignes':12s} {ref['auc']:7.4f} {ref['brier']:7.4f} {ref['ece']:7.4f}")
    print(f"{f'{len(X_contexte)} lignes':12s} {resultats['auc']:7.4f} "
          f"{resultats['brier']:7.4f} {resultats['ece']:7.4f}")
    print(f"Risque moyen predit : {resultats['risque_moyen_predit']:.4f} "
          f"(observe {resultats['taux_observe']:.4f})")

    CHEMIN_SORTIE.parent.mkdir(parents=True, exist_ok=True)
    with open(CHEMIN_SORTIE, "w") as fichier:
        json.dump(resultats, fichier, indent=2)
    print(f"\nResultats dans {CHEMIN_SORTIE}")


if __name__ == "__main__":
    main()