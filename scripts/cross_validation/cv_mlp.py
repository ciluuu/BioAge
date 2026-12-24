"""Cross-validation 5-folds pour le MLP (PyTorch).

A chaque fold, on entraine un nouveau MLP sur 4/5 du train avec les memes
hyperparametres que scripts/entrainement/entrainer_mlp.py (22 -> 64 -> 32 -> 1,
BCEWithLogitsLoss, early stopping, masquage des biomarqueurs a chaque epoch).

L'early stopping se fait sur 10 % du train du fold. Le fold de validation ne
sert qu'a mesurer les scores, comme pour les 3 autres modeles.
Le modele de chaque fold est sauvegarde dans models/cv_folds/.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.evaluation import ece
from src.mlp.mlp import (
    ajouter_masque_complet, entrainer_avec_early_stopping,
    predire_probas, sauvegarder_modele, standardiser,
)

CHEMIN_TRAIN = Path("data/processed/train.csv")
CHEMIN_SORTIE = Path("results/mlp/cv_5_folds.json")
DOSSIER_FOLDS = Path("models/cv_folds")
NOMBRE_FOLDS = 5
GRAINE = 42
PART_EARLY_STOPPING = 0.1
BIOMARQUEURS = [
    "albumine_g_L", "creatinine_umol_L", "glucose_mmol_L",
    "crp_mg_L", "lymphocytes_pct", "vgm_fL",
    "idr_pct", "pal_U_L", "leucocytes_1000_uL",
]


def charger_donnees():
    """Charge le train, applique log1p sur la CRP, renvoie X et y en numpy."""
    train = pd.read_csv(CHEMIN_TRAIN)
    train["crp_mg_L"] = np.log1p(train["crp_mg_L"])
    colonnes = ["age", "est_femme"] + BIOMARQUEURS
    X = train[colonnes].values.astype(np.float32)
    y = train["deces_10_ans"].values.astype(np.float32)
    return X, y


def faire_cv():
    """Lance la CV 5-folds et retourne les metriques agregees."""
    X, y = charger_donnees()
    kfold = StratifiedKFold(n_splits=NOMBRE_FOLDS, shuffle=True, random_state=GRAINE)

    aucs, briers, eces = [], [], []

    for num_fold, (idx_train, idx_val) in enumerate(kfold.split(X, y), start=1):
        X_train_fold, y_train_fold = X[idx_train], y[idx_train]
        X_val_fold, y_val_fold = X[idx_val], y[idx_val]

        # 10 % du train du fold reserves a l'early stopping
        X_apprentissage, X_arret, y_apprentissage, y_arret = train_test_split(
            X_train_fold, y_train_fold, test_size=PART_EARLY_STOPPING,
            stratify=y_train_fold, random_state=GRAINE,
        )

        # Standardisation ajustee sur la partie apprentissage uniquement
        X_apprentissage_std, moyennes, ecarts_types = standardiser(X_apprentissage, X_apprentissage)
        X_arret_std = (X_arret - moyennes) / ecarts_types
        X_val_std = (X_val_fold - moyennes) / ecarts_types

        modele = entrainer_avec_early_stopping(
            X_apprentissage_std, y_apprentissage, X_arret_std, y_arret
        )
        sauvegarder_modele(modele, moyennes, ecarts_types,
                           chemin=DOSSIER_FOLDS / f"mlp_fold_{num_fold}.pt")

        probas = predire_probas(modele, ajouter_masque_complet(X_val_std))

        auc = roc_auc_score(y_val_fold, probas)
        brier = brier_score_loss(y_val_fold, probas)
        ece_val = ece(y_val_fold, probas, n_bins=10)

        aucs.append(auc)
        briers.append(brier)
        eces.append(ece_val)
        print(f"  Fold {num_fold}/5 : AUC={auc:.4f}  Brier={brier:.4f}  ECE={ece_val:.4f}")

    return {
        "auc": {"valeurs": aucs, "moyenne": float(np.mean(aucs)), "ecart_type": float(np.std(aucs))},
        "brier": {"valeurs": briers, "moyenne": float(np.mean(briers)), "ecart_type": float(np.std(briers))},
        "ece": {"valeurs": eces, "moyenne": float(np.mean(eces)), "ecart_type": float(np.std(eces))},
    }


def main():
    print("Cross-validation 5-folds - MLP")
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