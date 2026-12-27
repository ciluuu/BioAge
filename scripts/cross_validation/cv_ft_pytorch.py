"""Cross-validation 5-folds du FT-Transformer ecrit en PyTorch, pour ses 3 representations
des biomarqueurs manquants (src/ft_transformer/ft_pytorch.py).

Pour chaque mode et chaque fold (memes folds que les autres modeles, graine 42) :
    1. 10 % des personnes du train du fold sont mises de cote pour l'early stopping,
       AVANT l'augmentation : une personne n'est jamais a la fois en apprentissage
       et en validation (comme pour le MLP) ;
    2. centrage-reduction sur la partie apprentissage seulement ;
    3. jeu augmente : version complete + 3 copies masquees (comme la logistique) ;
    4. entrainement, early stopping sur la perte de validation (log loss, patience 10),
       calculee sur la validation complete + 3 copies masquees, comme le MLP ;
    5. evaluation sur le fold de validation, de 0 a 7 biomarqueurs masques, avec les
       memes masques que scripts/analyse/fiabilite/analyser_folds_cv.py.

Critere de choix entre les modes, fixe avant de lancer :
    Brier moyen sur les 8 niveaux de masquage (0 a 7 biomarqueurs manquants), calcule
    dans chaque fold de validation de NHANES III, puis moyenne sur les 5 folds.
    Si deux modes sont a moins d'un ecart-type (entre folds) l'un de l'autre, on garde
    celui qui a le moins de parametres.
Le test NHANES IV n'est pas utilise ici.

Usage :
    python -m scripts.cross_validation.cv_ft_pytorch            # les 3 modes, plusieurs heures
    python -m scripts.cross_validation.cv_ft_pytorch --essai    # verification rapide
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from scripts.analyse.fiabilite.analyser_fiabilite import (
    CHEMIN_TRAIN, GRAINE, NIVEAUX_MANQUANTS, calculer_metriques, charger, tirer_masques_fixes,
)
from src.ft_transformer.ft_pytorch import (
    MODES, compter_parametres, entrainer_avec_early_stopping, predire_probas,
    preparer_entrees, sauvegarder_modele, standardiser,
)
from src.masquage.masquage import augmenter_avec_manquants
from src.prediction.prediction_lot import construire_masque

CHEMIN_SORTIE = Path("results/ft_pytorch/cv_modes.json")
DOSSIER_FOLDS = Path("models/cv_folds")
NOMBRE_FOLDS = 5
PART_EARLY_STOPPING = 0.1


def resumer(valeurs):
    """Valeurs par fold, moyenne et ecart-type."""
    return {"valeurs": [float(v) for v in valeurs],
            "moyenne": float(np.mean(valeurs)), "ecart_type": float(np.std(valeurs))}


def faire_cv_mode(mode, X, y, essai):
    """CV d'un mode. Renvoie les metriques par fold et les predictions hors fold."""
    kfold = StratifiedKFold(n_splits=NOMBRE_FOLDS, shuffle=True, random_state=GRAINE)
    folds = list(kfold.split(X, y))
    if essai:
        folds = folds[:1]

    par_fold = {"auc": [], "brier": [], "ece": [], "brier_masque_moyen": [], "epoch_arret": []}
    probas_oof = np.zeros((len(NIVEAUX_MANQUANTS), len(X)), dtype=np.float32)
    nb_parametres = None

    for num_fold, (idx_tr, idx_val) in enumerate(folds, start=1):
        debut = time.time()
        print(f"\n  --- {mode}, fold {num_fold}/{len(folds)} ---")

        # 1. validation pour l'early stopping : 10 % des personnes, avant l'augmentation
        X_app, X_arret, y_app, y_arret = train_test_split(
            X[idx_tr], y[idx_tr], test_size=PART_EARLY_STOPPING,
            stratify=y[idx_tr], random_state=GRAINE,
        )
        # 2. centrage-reduction sur l'apprentissage seulement
        moyennes, ecarts_types = standardiser(X_app)
        # 3. jeu augmente : complet + 3 copies masquees
        X_aug, masque_aug, y_aug = augmenter_avec_manquants(
            X_app, y_app, n_copies=3, taux_max=7, valeur_manquante=0.0, graine=GRAINE,
        )
        entrees_app = preparer_entrees(X_aug, masque_aug, moyennes, ecarts_types)
        # validation : complete + 3 copies masquees, masques fixes (comme le MLP)
        X_arret_aug, masque_arret_aug, y_arret_aug = augmenter_avec_manquants(
            X_arret, y_arret, n_copies=3, taux_max=7, valeur_manquante=0.0, graine=GRAINE,
        )
        entrees_arret = preparer_entrees(X_arret_aug, masque_arret_aug, moyennes, ecarts_types)

        # 4. entrainement
        modele, epoch_arret = entrainer_avec_early_stopping(
            mode, entrees_app, y_aug, entrees_arret, y_arret_aug,
            nb_epochs=3 if essai else 100,
        )
        nb_parametres = compter_parametres(modele)
        if not essai:
            sauvegarder_modele(modele, moyennes, ecarts_types,
                               DOSSIER_FOLDS / f"ft_pytorch_{mode}_fold_{num_fold}.pt")

        # 5. evaluation sur le fold de validation, de 0 a 7 biomarqueurs masques
        X_val, y_val = X[idx_val], y[idx_val]
        briers = []
        for i, k in enumerate(NIVEAUX_MANQUANTS):
            presents = tirer_masques_fixes(len(X_val), k, graine=GRAINE + 100 * num_fold + k)
            entrees_val = preparer_entrees(X_val, construire_masque(presents),
                                           moyennes, ecarts_types)
            probas = predire_probas(modele, *entrees_val)
            probas_oof[i, idx_val] = probas
            metriques = calculer_metriques(y_val, probas)
            briers.append(metriques["brier"])
            if k == 0:
                for cle in ("auc", "brier", "ece"):
                    par_fold[cle].append(metriques[cle])

        par_fold["brier_masque_moyen"].append(float(np.mean(briers)))
        par_fold["epoch_arret"].append(epoch_arret)
        print(f"  fold complet : AUC={par_fold['auc'][-1]:.4f}  Brier={par_fold['brier'][-1]:.4f}"
              f"  ECE={par_fold['ece'][-1]:.4f} | Brier moyen 0-7 manquants "
              f"{par_fold['brier_masque_moyen'][-1]:.4f} | arret epoch {epoch_arret}"
              f" | {(time.time() - debut) / 60:.1f} min")

    return par_fold, probas_oof, nb_parametres


def resumer_hors_fold(probas_oof, y):
    """Risque moyen, AUC, Brier et ECE des predictions hors fold, par niveau de masquage."""
    resultats = {"risque_moyen": [], "auc": [], "brier": [], "ece": []}
    for i in range(len(NIVEAUX_MANQUANTS)):
        metriques = calculer_metriques(y, probas_oof[i])
        resultats["risque_moyen"].append(float(probas_oof[i].mean()))
        for cle in ("auc", "brier", "ece"):
            resultats[cle].append(metriques[cle])
    return resultats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--essai", action="store_true",
                        help="1 fold, 3 epochs, 3000 personnes : verifie que tout tourne")
    essai = parser.parse_args().essai

    X, y = charger(CHEMIN_TRAIN)
    if essai:
        indices = np.random.default_rng(GRAINE).choice(len(X), size=min(3000, len(X)),
                                                       replace=False)
        X, y = X[indices], y[indices]
    print(f"FT-Transformer PyTorch, {len(X)} personnes, modes : {', '.join(MODES)}"
          + ("  [ESSAI]" if essai else ""))

    resultats = {"critere": "Brier moyen sur 0 a 7 biomarqueurs manquants, hors fold, "
                            "moyenne sur les 5 folds", "modes": {}}
    for mode in MODES:
        par_fold, probas_oof, nb_parametres = faire_cv_mode(mode, X, y, essai)
        resultats["modes"][mode] = {
            "parametres": nb_parametres,
            "fold_complet": {cle: resumer(par_fold[cle]) for cle in ("auc", "brier", "ece")},
            "brier_masque_moyen": resumer(par_fold["brier_masque_moyen"]),
            "epoch_arret": par_fold["epoch_arret"],
        }
        if not essai:
            resultats["modes"][mode]["hors_fold"] = resumer_hors_fold(probas_oof, y)

    print("\n" + "-" * 78)
    print(f"{'mode':20s} {'param.':>8s} {'AUC':>16s} {'Brier':>16s} {'Brier 0-7 (critere)':>20s}")
    for mode, r in resultats["modes"].items():
        auc, brier, critere = (r["fold_complet"]["auc"], r["fold_complet"]["brier"],
                               r["brier_masque_moyen"])
        print(f"{mode:20s} {r['parametres']:8d} "
              f"{auc['moyenne']:.4f} ± {auc['ecart_type']:.4f} "
              f"{brier['moyenne']:.4f} ± {brier['ecart_type']:.4f} "
              f"{critere['moyenne']:.4f} ± {critere['ecart_type']:.4f}")

    if essai:
        print("\nEssai termine : rien n'est enregistre.")
        return
    CHEMIN_SORTIE.parent.mkdir(parents=True, exist_ok=True)
    with open(CHEMIN_SORTIE, "w") as fichier:
        json.dump(resultats, fichier, indent=2)
    print(f"\nResultats dans {CHEMIN_SORTIE}, modeles dans {DOSSIER_FOLDS}/")


if __name__ == "__main__":
    main()