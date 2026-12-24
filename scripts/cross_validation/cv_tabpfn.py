"""Cross-validation 5-folds pour TabPFN.

TabPFN n'a pas de phase d'entrainement classique : on lui passe un 'contexte'
(des exemples avec leur cible) + les personnes a predire, et il sort les
probas en une passe. Comme le modele final, le contexte de chaque fold est
fait de 5000 lignes completes tirees au hasard ; TabPFN gere les biomarqueurs
manquants nativement (NaN).

Memes 11 colonnes que les autres modeles. Le contexte de chaque fold est
sauvegarde dans models/cv_folds/ : pour TabPFN, le "modele" d'un fold,
c'est son contexte.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from tabpfn import TabPFNClassifier

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.evaluation import ece

CHEMIN_TRAIN = Path("data/processed/train.csv")
CHEMIN_SORTIE = Path("results/tabpfn/cv_5_folds.json")
DOSSIER_FOLDS = Path("models/cv_folds")
NOMBRE_FOLDS = 5
TAILLE_CONTEXTE = 5000
GRAINE = 42
BIOMARQUEURS = [
    "albumine_g_L", "creatinine_umol_L", "glucose_mmol_L",
    "crp_mg_L", "lymphocytes_pct", "vgm_fL",
    "idr_pct", "pal_U_L", "leucocytes_1000_uL",
]


def charger_donnees():
    """Charge le train (11 colonnes du projet, CRP en log1p) en numpy."""
    train = pd.read_csv(CHEMIN_TRAIN)
    train["crp_mg_L"] = np.log1p(train["crp_mg_L"])
    colonnes = ["age", "est_femme"] + BIOMARQUEURS
    X = train[colonnes].values.astype(np.float32)
    y = train["deces_10_ans"].values.astype(np.float32)
    return X, y


def tirer_contexte(X, y, taille, generateur):
    """Tire `taille` lignes au hasard si X est plus grand, sinon renvoie X."""
    if len(X) <= taille:
        return X, y
    indices = generateur.choice(len(X), size=taille, replace=False)
    return X[indices], y[indices]


def faire_cv():
    """Lance la CV 5-folds et retourne les metriques agregees."""
    X, y = charger_donnees()
    kfold = StratifiedKFold(n_splits=NOMBRE_FOLDS, shuffle=True, random_state=GRAINE)
    generateur = np.random.default_rng(seed=GRAINE)
    DOSSIER_FOLDS.mkdir(parents=True, exist_ok=True)

    aucs, briers, eces = [], [], []

    for num_fold, (idx_train, idx_val) in enumerate(kfold.split(X, y), start=1):
        X_contexte, y_contexte = tirer_contexte(
            X[idx_train], y[idx_train], TAILLE_CONTEXTE, generateur
        )
        np.savez(DOSSIER_FOLDS / f"tabpfn_fold_{num_fold}.npz", X=X_contexte, y=y_contexte)

        modele = TabPFNClassifier(device="cpu", ignore_pretraining_limits=True)
        modele.fit(X_contexte, y_contexte)

        # Evaluation sur le fold de validation COMPLET
        probas = modele.predict_proba(X[idx_val])[:, 1]
        y_val = y[idx_val]

        auc = roc_auc_score(y_val, probas)
        brier = brier_score_loss(y_val, probas)
        ece_val = ece(y_val, probas, n_bins=10)

        aucs.append(auc)
        briers.append(brier)
        eces.append(ece_val)
        print(f"  Fold {num_fold}/5 : AUC={auc:.4f}  Brier={brier:.4f}  ECE={ece_val:.4f}")

    return {
        "auc": {"valeurs": aucs, "moyenne": float(np.mean(aucs)), "ecart_type": float(np.std(aucs))},
        "brier": {"valeurs": briers, "moyenne": float(np.mean(briers)), "ecart_type": float(np.std(briers))},
        "ece": {"valeurs": eces, "moyenne": float(np.mean(eces)), "ecart_type": float(np.std(eces))},
        "taille_contexte": TAILLE_CONTEXTE,
    }


def main():
    print(f"Cross-validation 5-folds - TabPFN (contexte {TAILLE_CONTEXTE} lignes)")
    print("-" * 60)
    resultats = faire_cv()
    print("-" * 60)
    print(f"AUC   : {resultats['auc']['moyenne']:.4f} +/- {resultats['auc']['ecart_type']:.4f}")
    print(f"Brier : {resultats['brier']['moyenne']:.4f} +/- {resultats['brier']['ecart_type']:.4f}")
    print(f"ECE   : {resultats['ece']['moyenne']:.4f} +/- {resultats['ece']['ecart_type']:.4f}")

    CHEMIN_SORTIE.parent.mkdir(parents=True, exist_ok=True)
    with CHEMIN_SORTIE.open("w") as f:
        json.dump(resultats, f, indent=2)
    print(f"\nSauvegarde : {CHEMIN_SORTIE}")


if __name__ == "__main__":
    main()