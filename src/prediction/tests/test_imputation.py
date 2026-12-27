"""Tests de l'imputation multiple par plus proches voisins."""
import numpy as np
import pytest

from src.prediction.imputation import (
    chercher_voisins, completer, estimer_age_personne, predire_age_impute, preparer_donneurs,
)
from src.prediction.prediction_lot import BIOMARQUEURS


def faux_donneurs(n=200, graine=0):
    """Bilans complets aleatoires : age, sexe 0/1, 9 biomarqueurs."""
    rng = np.random.default_rng(graine)
    X = rng.normal(size=(n, 11)).astype(np.float32)
    X[:, 0] = rng.uniform(20, 90, n)
    X[:, 1] = rng.integers(0, 2, n)
    return X


def faux_modele(X, presents):
    """Risque qui depend de l'age et du premier biomarqueur."""
    return 1 / (1 + np.exp(-(0.08 * (X[:, 0] - 60) + X[:, 2])))


def test_valeurs_presentes_gardees():
    donneurs = preparer_donneurs(faux_donneurs())
    X = faux_donneurs(5, graine=1)
    presents = np.zeros((5, 9), dtype=np.float32)
    presents[:, [0, 3]] = 1
    complets = completer(X, presents, donneurs, chercher_voisins(donneurs, X, presents, 4))
    assert np.allclose(complets[:, :, [0, 1, 2, 5]], X[:, None, [0, 1, 2, 5]])


def test_voisins_du_meme_sexe():
    donneurs = preparer_donneurs(faux_donneurs())
    X = faux_donneurs(20, graine=2)
    presents = np.ones((20, 9), dtype=np.float32)
    presents[:, 4:] = 0
    indices = chercher_voisins(donneurs, X, presents, 5)
    assert (donneurs["X"][indices, 1] == X[:, 1:2]).all()


def test_bilan_complet_sans_marge():
    donneurs = preparer_donneurs(faux_donneurs())
    X = faux_donneurs(5, graine=3)
    resultat = predire_age_impute(faux_modele, X, np.ones((5, 9), dtype=np.float32), donneurs, 4)
    assert np.allclose(resultat["marge"], 0)
    assert np.allclose(resultat["risque"], faux_modele(X, None), atol=1e-6)


def test_une_personne_comme_un_lot():
    donneurs = preparer_donneurs(faux_donneurs())
    X = faux_donneurs(6, graine=4)
    presents = np.zeros((6, 9), dtype=np.float32)
    presents[:, :2] = 1
    lot = predire_age_impute(faux_modele, X, presents, donneurs, 4)
    seul = predire_age_impute(faux_modele, X[2:3], presents[2:3], donneurs, 4)
    assert np.isclose(lot["age"][2], seul["age"][0])


def test_personne_comme_le_lot():
    """La fonction de l'application donne le meme age que la methode des analyses."""
    donneurs = preparer_donneurs(faux_donneurs())
    X = faux_donneurs(1, graine=5)
    valeurs = {BIOMARQUEURS[0]: float(X[0, 2]), BIOMARQUEURS[3]: float(np.expm1(X[0, 5]))}
    presents = np.zeros((1, 9), dtype=np.float32)
    presents[0, [0, 3]] = 1
    lot = predire_age_impute(faux_modele, X, presents, donneurs, 4)
    seul = estimer_age_personne(faux_modele, float(X[0, 0]), int(X[0, 1]), valeurs, donneurs, 4)
    assert np.isclose(seul["age_biologique"], lot["age"][0], atol=1e-4)
    assert seul["nb_biomarqueurs"] == 2


def test_au_moins_deux_biomarqueurs():
    donneurs = preparer_donneurs(faux_donneurs())
    with pytest.raises(ValueError):
        estimer_age_personne(faux_modele, 40, 1, {BIOMARQUEURS[0]: 45.0}, donneurs)


def test_biomarqueur_inconnu():
    donneurs = preparer_donneurs(faux_donneurs())
    with pytest.raises(ValueError):
        estimer_age_personne(faux_modele, 40, 1, {"albumine": 45.0, "glucose": 5.0}, donneurs)