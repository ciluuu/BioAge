"""Chargement, prediction et contexte de TabPFN."""
from pathlib import Path

import joblib
import numpy as np

from src.conversion.conversion import risque_vers_age_biologique
from src.masquage.masquage import augmenter_avec_manquants

CHEMIN_MODELE = Path("models/tabpfn.pkl")
TAILLE_CONTEXTE = 5000


def charger_modele_tabpfn(chemin=CHEMIN_MODELE):
    """Charge le TabPFN sauvegarde (contexte compris)."""
    return joblib.load(chemin)


def predire_pour_une_personne_tabpfn(modele, valeurs_11):
    """Predit l'age biologique et le risque pour une personne (NaN si manquant)."""
    X_entree = valeurs_11.reshape(1, -1)
    risque = float(modele.predict_proba(X_entree)[0, 1])
    return risque_vers_age_biologique(risque), risque


def construire_contexte(X_train, y_train, graine=42):
    """Contexte de TabPFN tire du meme jeu augmente que les autres modeles.

    On empile la version complete + 3 copies ou 0 a 7 biomarqueurs sont
    masques (NaN, que TabPFN gere nativement), puis on tire TAILLE_CONTEXTE
    lignes au hasard.

    Parameters
    ----------
    X_train : ndarray (n, 11)
        age, est_femme, 9 biomarqueurs (CRP en log1p).
    y_train : ndarray (n,)
    graine : int

    Returns
    -------
    X_contexte, y_contexte : ndarray
    """
    X_aug, _, y_aug = augmenter_avec_manquants(
        X_train, y_train, n_copies=3, taux_max=7, valeur_manquante=np.nan, graine=graine
    )
    rng = np.random.default_rng(seed=graine)
    indices = rng.choice(len(X_aug), size=min(TAILLE_CONTEXTE, len(X_aug)), replace=False)
    return X_aug[indices], y_aug[indices]