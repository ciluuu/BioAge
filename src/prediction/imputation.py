"""Imputation multiple des biomarqueurs manquants par plus proches voisins.

Avec un bilan partiel, un modele calibre donne le risque moyen des personnes
semblables. Converti en age, ce risque moyen vieillit les bilans partiels, car
l'age depend du logarithme du risque (voir scripts/analyse/bilans_partiels/diagnostic_decalage_age.py).

Ici, on cherche plutot l'age qu'aurait donne le bilan complet :
    1. on cherche, dans une base de donneurs aux bilans complets (NHANES III),
       les NB_VOISINS personnes du meme sexe les plus proches sur l'age et sur
       les biomarqueurs presents seulement ;
    2. chaque voisin fournit ses valeurs pour les biomarqueurs manquants : on
       obtient NB_VOISINS bilans complets plausibles ;
    3. le modele predit le risque de chacun, converti en age ;
    4. on resume par la moyenne des ages (l'age affiche) et leur ecart-type (la marge).
Les valeurs saisies par la personne ne sont jamais modifiees.

Pour l'application : charger_donneurs() une fois, puis estimer_age_personne()
pour chaque utilisateur. Les analyses utilisent predire_age_impute(), la meme
methode en lot.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from src.conversion.conversion import risque_vers_age_biologique
from src.prediction.prediction_lot import BIOMARQUEURS

CHEMIN_DONNEURS = Path("data/processed/train.csv")      # NHANES III, bilans complets
NB_VOISINS = 10
MIN_BIOMARQUEURS = 2
COLONNE_AGE = 0
COLONNE_SEXE = 1
PREMIER_BIOMARQUEUR = 2
COLONNES_DISTANCE = [COLONNE_AGE] + list(range(PREMIER_BIOMARQUEUR, 11))   # age + 9 biomarqueurs

ages_depuis_risques = np.vectorize(risque_vers_age_biologique, otypes=[float])


def preparer_donneurs(X_donneurs):
    """Base de donneurs et standardisation utilisee pour la distance.

    Parameters
    ----------
    X_donneurs : ndarray (n, 11)
        Bilans complets : age, est_femme, 9 biomarqueurs (CRP en log1p).

    Returns
    -------
    dict
        X (bilans), Z (colonnes de distance standardisees), moyennes, ecarts.
    """
    moyennes = X_donneurs[:, COLONNES_DISTANCE].mean(axis=0)
    ecarts = X_donneurs[:, COLONNES_DISTANCE].std(axis=0)
    return {"X": X_donneurs, "Z": (X_donneurs[:, COLONNES_DISTANCE] - moyennes) / ecarts,
            "moyennes": moyennes, "ecarts": ecarts}


def chercher_voisins(donneurs, X, presents, nb_voisins=NB_VOISINS):
    """Indices des donneurs les plus proches de chaque personne.

    La distance (euclidienne, variables standardisees) porte sur l'age et les
    biomarqueurs presents de la personne ; les voisins sont du meme sexe.

    Parameters
    ----------
    donneurs : dict
        Sortie de preparer_donneurs.
    X : ndarray (n, 11)
        Personnes a completer (valeurs des manquants quelconques).
    presents : ndarray (n, 9)
        1 si le biomarqueur est renseigne, 0 sinon.
    nb_voisins : int

    Returns
    -------
    ndarray (n, nb_voisins)
        Indices des voisins dans la base de donneurs.
    """
    Z = (X[:, COLONNES_DISTANCE] - donneurs["moyennes"]) / donneurs["ecarts"]
    indices = np.zeros((len(X), nb_voisins), dtype=int)
    # Un groupe = meme sexe et meme combinaison de biomarqueurs presents
    cles = np.column_stack([X[:, COLONNE_SEXE], presents])
    for cle in np.unique(cles, axis=0):
        lignes = np.where((cles == cle).all(axis=1))[0]
        colonnes = np.concatenate([[True], cle[1:] == 1])          # age + presents
        candidats = np.where(donneurs["X"][:, COLONNE_SEXE] == cle[0])[0]
        voisins = NearestNeighbors(n_neighbors=nb_voisins).fit(donneurs["Z"][candidats][:, colonnes])
        _, idx = voisins.kneighbors(Z[lignes][:, colonnes])
        indices[lignes] = candidats[idx]
    return indices


def completer(X, presents, donneurs, indices):
    """Bilans completes : valeurs presentes gardees, manquantes prises chez chaque voisin.

    Returns
    -------
    ndarray (n, nb_voisins, 11)
    """
    voisins = donneurs["X"][indices]                                  # (n, K, 11)
    complets = np.repeat(X[:, None, :], indices.shape[1], axis=1).astype(np.float32)
    manquants = (presents == 0)[:, None, :]                           # (n, 1, 9)
    complets[:, :, PREMIER_BIOMARQUEUR:] = np.where(
        manquants, voisins[:, :, PREMIER_BIOMARQUEUR:], complets[:, :, PREMIER_BIOMARQUEUR:])
    return complets


def predire_age_impute(predire_lot, X, presents, donneurs, nb_voisins=NB_VOISINS):
    """Age biologique d'un bilan partiel par imputation multiple.

    Parameters
    ----------
    predire_lot : callable
        (X, presents) -> probas, par exemple une fonction predire_lot_* de prediction_lot.
    X, presents : ndarray (n, 11), (n, 9)
    donneurs : dict
        Sortie de preparer_donneurs.
    nb_voisins : int

    Returns
    -------
    dict
        risque (n,) : moyenne des risques ; age (n,) : moyenne des ages ;
        marge (n,) : ecart-type des ages (0 pour un bilan complet).
    """
    indices = chercher_voisins(donneurs, X, presents, nb_voisins)
    complets = completer(X, presents, donneurs, indices)
    n = len(X)
    risques = predire_lot(complets.reshape(n * nb_voisins, -1),
                          np.ones((n * nb_voisins, presents.shape[1]), dtype=np.float32))
    risques = np.asarray(risques).reshape(n, nb_voisins)
    ages = ages_depuis_risques(risques)
    return {"risque": risques.mean(axis=1), "age": ages.mean(axis=1), "marge": ages.std(axis=1, ddof=1)}


def charger_donneurs(chemin=CHEMIN_DONNEURS):
    """Base de donneurs a partir d'un CSV de bilans complets (CRP en mg/L).

    Meme preparation que les analyses : CRP en log1p, colonnes age, est_femme,
    puis les 9 biomarqueurs dans l'ordre de BIOMARQUEURS.
    """
    donnees = pd.read_csv(chemin)
    donnees["crp_mg_L"] = np.log1p(donnees["crp_mg_L"])
    X = donnees[["age", "est_femme"] + BIOMARQUEURS].to_numpy(dtype=np.float32)
    return preparer_donneurs(X)


def estimer_age_personne(predire_lot, age, est_femme, valeurs, donneurs, nb_voisins=NB_VOISINS):
    """Age biologique d'une personne, a partir des biomarqueurs qu'elle a saisis.

    Parameters
    ----------
    predire_lot : callable
        (X, presents) -> probas, par exemple une fonction predire_lot_* de prediction_lot.
    age : float
        Age civil en annees.
    est_femme : int
        1 pour une femme, 0 pour un homme.
    valeurs : dict
        Nom du biomarqueur (cle de BIOMARQUEURS) -> valeur saisie, dans les unites
        des donnees (CRP en mg/L, sans log). Les biomarqueurs absents du dict, ou a
        None, sont manquants.
    donneurs : dict
        Sortie de charger_donneurs.
    nb_voisins : int

    Returns
    -------
    dict
        age_biologique, marge (ecart-type des ages des voisins, 0 pour un bilan
        complet), risque_10_ans et nb_biomarqueurs.
    """
    inconnus = set(valeurs) - set(BIOMARQUEURS)
    if inconnus:
        raise ValueError(f"Biomarqueurs inconnus : {sorted(inconnus)}")
    if est_femme not in (0, 1):
        raise ValueError("est_femme doit valoir 0 ou 1.")
    presents = np.array([[valeurs.get(bio) is not None for bio in BIOMARQUEURS]], dtype=np.float32)
    if presents.sum() < MIN_BIOMARQUEURS:
        raise ValueError(f"Il faut au moins {MIN_BIOMARQUEURS} biomarqueurs.")

    X = np.zeros((1, 2 + len(BIOMARQUEURS)), dtype=np.float32)
    X[0, COLONNE_AGE], X[0, COLONNE_SEXE] = age, est_femme
    for j, bio in enumerate(BIOMARQUEURS):
        if valeurs.get(bio) is not None:
            X[0, PREMIER_BIOMARQUEUR + j] = np.log1p(valeurs[bio]) if bio == "crp_mg_L" else valeurs[bio]

    resultat = predire_age_impute(predire_lot, X, presents, donneurs, nb_voisins)
    return {"age_biologique": float(resultat["age"][0]), "marge": float(resultat["marge"][0]),
            "risque_10_ans": float(resultat["risque"][0]), "nb_biomarqueurs": int(presents.sum())}