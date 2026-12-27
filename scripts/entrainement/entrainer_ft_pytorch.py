"""Entraine le FT-Transformer PyTorch final sur NHANES III et l'evalue sur NHANES IV.

Configuration : celle retenue par le reglage des hyperparametres
(results/reglage/reglage_ft.json), mode "token_appris".
Meme recette que dans le reglage : 10 % des personnes pour l'early stopping, tirees
avant l'augmentation ; jeu augmente x4 ; early stopping sur la log loss de la
validation complete + 3 copies masquees.
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from scripts.analyse.fiabilite.analyser_fiabilite import (
    CHEMIN_TEST, CHEMIN_TRAIN, GRAINE, calculer_metriques, charger,
)
from src.ft_transformer.ft_pytorch import (
    compter_parametres, entrainer_avec_early_stopping, predire_probas,
    preparer_entrees, sauvegarder_modele, standardiser,
)
from src.masquage.masquage import augmenter_avec_manquants

CHEMIN_MODELE = Path("models/ft_pytorch.pt")
CHEMIN_SORTIE = Path("results/ft_pytorch")
CHEMIN_REGLAGE = Path("results/reglage/reglage_ft.json")
MODE = "token_appris"


def charger_config_retenue(chemin=CHEMIN_REGLAGE):
    """Configuration retenue par le reglage des hyperparametres."""
    with open(chemin) as fichier:
        reglage = json.load(fichier)
    return reglage["configurations"][reglage["choix"]["retenue"]]["config"]


def main():
    X_train, y_train = charger(CHEMIN_TRAIN)
    X_test, y_test = charger(CHEMIN_TEST)
    config = charger_config_retenue()
    print(f"Train : {len(y_train)}  |  Test : {len(y_test)}")
    print(f"Configuration retenue par le reglage : {config}, mode {MODE}")

    # 10 % des personnes pour l'early stopping, avant toute augmentation
    X_app, X_arret, y_app, y_arret = train_test_split(
        X_train, y_train, test_size=0.1, stratify=y_train, random_state=GRAINE,
    )
    moyennes, ecarts_types = standardiser(X_app)
    X_aug, masque_aug, y_aug = augmenter_avec_manquants(
        X_app, y_app, n_copies=3, taux_max=7, valeur_manquante=0.0, graine=GRAINE)
    X_arret_aug, masque_arret_aug, y_arret_aug = augmenter_avec_manquants(
        X_arret, y_arret, n_copies=3, taux_max=7, valeur_manquante=0.0, graine=GRAINE)

    modele, epoch_arret = entrainer_avec_early_stopping(
        MODE,
        preparer_entrees(X_aug, masque_aug, moyennes, ecarts_types), y_aug,
        preparer_entrees(X_arret_aug, masque_arret_aug, moyennes, ecarts_types), y_arret_aug,
        **config,
    )

    entrees_test = preparer_entrees(X_test, np.ones_like(X_test), moyennes, ecarts_types)
    metriques = calculer_metriques(y_test, predire_probas(modele, *entrees_test))
    metriques.update({"mode": MODE, "config": config, "epoch_arret": epoch_arret,
                      "parametres": compter_parametres(modele)})
    print(f"\n  AUC={metriques['auc']:.4f}  Brier={metriques['brier']:.4f}  ECE={metriques['ece']:.4f}"
          f"  (arret epoch {epoch_arret}, {metriques['parametres']} parametres)")

    sauvegarder_modele(modele, moyennes, ecarts_types, CHEMIN_MODELE)
    CHEMIN_SORTIE.mkdir(parents=True, exist_ok=True)
    with open(CHEMIN_SORTIE / "metriques.json", "w") as fichier:
        json.dump(metriques, fichier, indent=2)
    print(f"\nModele dans {CHEMIN_MODELE}, metriques dans {CHEMIN_SORTIE}/metriques.json")


if __name__ == "__main__":
    main()