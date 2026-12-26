"""Prediction en lot des modeles, avec biomarqueurs manquants.

Entrees communes :
    X : ndarray (n, 11) -> age, est_femme, 9 biomarqueurs (CRP deja en log1p).
    presents : ndarray (n, 9) -> 1 si le biomarqueur est renseigne, 0 sinon.
Sortie : ndarray (n,) des probabilites de deces a 10 ans.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from src.ft_transformer.ft_pytorch import predire_probas as predire_probas_ft_pytorch
from src.ft_transformer.ft_pytorch import preparer_entrees as preparer_entrees_ft_pytorch
from src.logistique.logistique import _charger_modele as charger_modele_logistique
from src.mlp.mlp import predire_probas

CHEMIN_TRAIN = Path("data/processed/train.csv")
NB_FEATURES = 11
BIOMARQUEURS = [
    "albumine_g_L", "creatinine_umol_L", "glucose_mmol_L",
    "crp_mg_L", "lymphocytes_pct", "vgm_fL",
    "idr_pct", "pal_U_L", "leucocytes_1000_uL",
]


def construire_masque(presents):
    """Masque (n, 11) : age et sexe toujours a 1, puis les 9 biomarqueurs."""
    masque = np.ones((len(presents), NB_FEATURES), dtype=np.float32)
    masque[:, 2:] = presents
    return masque


def moyennes_train_bio(chemin=CHEMIN_TRAIN):
    """Moyennes des 9 biomarqueurs sur le train (CRP en log1p)."""
    train = pd.read_csv(chemin)
    train["crp_mg_L"] = np.log1p(train["crp_mg_L"])
    return train[BIOMARQUEURS].mean()


def predire_lot_logistique(X, presents, donnees=None):
    """Logistique. donnees = dict {modele, scaler} ; par defaut le modele final."""
    if donnees is None:
        donnees = charger_modele_logistique()
    masque = construire_masque(presents)
    X_std = donnees["scaler"].transform(X).astype(np.float32) * masque
    entree = np.concatenate([X_std, masque], axis=1)
    return donnees["modele"].predict_proba(entree)[:, 1]


def predire_lot_mlp(donnees, X, presents):
    """MLP. donnees = dict renvoye par src.mlp.mlp.charger_modele."""
    masque = construire_masque(presents)
    X_std = ((X - donnees["moyennes"]) / donnees["ecarts_types"]).astype(np.float32) * masque
    entree = np.concatenate([X_std, masque], axis=1).astype(np.float32)
    return predire_probas(donnees["modele"], entree)


def predire_lot_ft(modele, X, presents, moyennes_bio):
    """FT-Transformer : imputation par la moyenne + colonnes manquant_<X>."""
    colonnes = {"age": X[:, 0], "est_femme": X[:, 1].astype(int)}
    for j, bio in enumerate(BIOMARQUEURS):
        present = presents[:, j] == 1
        colonnes[bio] = np.where(present, X[:, 2 + j], moyennes_bio[bio])
        colonnes[f"manquant_{bio}"] = (~present).astype(int)
    preds = modele.predict(pd.DataFrame(colonnes))
    colonne_proba = next(
        c for c in preds.columns if c.endswith("_1_probability") or c == "1_probability"
    )
    return preds[colonne_proba].to_numpy()


def predire_lot_ft_pytorch(donnees, X, presents):
    """FT-Transformer ecrit en PyTorch. donnees = dict renvoye par
    src.ft_transformer.ft_pytorch.charger_modele (le mode est dans le modele)."""
    masque = construire_masque(presents)
    entrees = preparer_entrees_ft_pytorch(X.astype(np.float32), masque,
                                          donnees["moyennes"], donnees["ecarts_types"])
    return predire_probas_ft_pytorch(donnees["modele"], *entrees)


def predire_lot_tabpfn(modele, X, presents):
    """TabPFN : NaN a la place des biomarqueurs manquants (gestion native)."""
    X_nan = X.copy()
    X_nan[:, 2:][presents == 0] = np.nan
    return modele.predict_proba(X_nan)[:, 1]