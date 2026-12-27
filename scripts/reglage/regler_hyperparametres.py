"""Reglage des hyperparametres de la logistique, du MLP et du FT-Transformer (token appris).

Meme procedure et meme regle de choix pour les trois modeles, fixees AVANT de lancer.

Grilles :
    Logistique : force de regularisation C {0.01, 0.1, 1, 10} (1 = valeur par defaut).
    MLP : largeur {32, 64} x couches cachees {1, 2} x dropout {0.1, 0.3}
          (2 couches = largeur puis largeur / 2, comme 64 -> 32)
    FT  : dimension des tokens {16, 32} x blocs d'attention {1, 3} x dropout {0.1, 0.3}
          (8 tetes d'attention, mode "token_appris")
Recette de la logistique (comme scripts/cross_validation/cv_logistique.py) : tout le train
du fold, centrage-reduction, jeu augmente x4, entrainement jusqu'a convergence.
Fixe pour le MLP et le FT : Adam, lr 1e-3, weight decay 1e-5, lots de 128, 100 epochs au
plus, early stopping sur la perte de validation (log loss, patience 10). La validation
compte 10 % des personnes du train du fold, tirees avant toute augmentation, et contient
leur version complete + 3 copies masquees. Nouveau masque a chaque epoch pour le MLP,
jeu augmente x4 pour le FT.

Folds : les memes que les autres modeles (StratifiedKFold 5, graine 42). Evaluation sur
chaque fold de validation, de 0 a 7 biomarqueurs masques, avec les memes masques que
scripts/analyse/fiabilite/analyser_folds_cv.py. Le test NHANES IV n'est pas utilise.

Critere et regle de choix :
    1. Critere : Brier moyen sur les 8 niveaux de masquage, dans chaque fold, puis
       moyenne sur les 5 folds.
    2. Une configuration est ecartee si son risque moyen hors fold varie de plus de 5 %
       entre 0 et 7 biomarqueurs manquants : masquer au hasard ne doit pas changer le
       risque moyen.
    3. Parmi les autres, la meilleure a le critere le plus bas.
    4. Regle d'une erreur-type, appariee : une configuration est equivalente a la
       meilleure si son ecart moyen au meilleur, fold par fold, est inferieur a
       l'erreur-type de cet ecart (ecart-type des 5 ecarts / racine de 5). Parmi les
       configurations equivalentes, on garde celle qui a le moins de parametres ; a
       nombre de parametres egal, celle qui a le critere le plus bas.

Usage :
    python -m scripts.reglage.regler_hyperparametres --modele logistique
    python -m scripts.reglage.regler_hyperparametres --modele mlp
    python -m scripts.reglage.regler_hyperparametres --modele ft
    ajouter --essai pour une verification rapide (1 fold, 3 epochs, 2 configurations).
Le fichier de resultats est complete apres chaque configuration : en cas d'arret, une
relance reprend la ou le calcul s'etait arrete.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from scripts.analyse.fiabilite.analyser_fiabilite import (
    CHEMIN_TRAIN, GRAINE, NIVEAUX_MANQUANTS, calculer_metriques, charger, tirer_masques_fixes,
)
from src.ft_transformer import ft_pytorch
from src.masquage.masquage import augmenter_avec_manquants
from src.mlp import mlp
from src.prediction.prediction_lot import (
    predire_lot_ft_pytorch, predire_lot_logistique, predire_lot_mlp,
)

DOSSIER_SORTIE = Path("results/reglage")
DOSSIER_MODELES = Path("models/reglage")
NOMBRE_FOLDS = 5
PART_EARLY_STOPPING = 0.1
DERIVE_MAX = 0.05          # variation relative maximale du risque moyen entre 0 et 7 manquants

GRILLES = {
    "logistique": [{"C": C} for C in (0.01, 0.1, 1.0, 10.0)],
    "mlp": [{"couches": [largeur] if profondeur == 1 else [largeur, largeur // 2],
             "dropout": dropout}
            for largeur in (32, 64) for profondeur in (1, 2) for dropout in (0.1, 0.3)],
    "ft": [{"dim": dim, "nb_blocs": nb_blocs, "dropout": dropout}
           for dim in (16, 32) for nb_blocs in (1, 3) for dropout in (0.1, 0.3)],
}


def nom_configuration(modele, config):
    """Nom court et lisible, par exemple logistique_C1.0, mlp_64-32_d0.3 ou ft_dim32_b3_d0.1."""
    if modele == "logistique":
        return f"logistique_C{config['C']}"
    if modele == "mlp":
        return f"mlp_{'-'.join(map(str, config['couches']))}_d{config['dropout']}"
    return f"ft_dim{config['dim']}_b{config['nb_blocs']}_d{config['dropout']}"


def entrainer_fold(modele, config, X_tr, y_tr, nb_epochs):
    """Entraine un modele sur le train d'un fold, avec la recette de ce modele.

    Returns
    -------
    predire : fonction (X, presents) -> probabilites
    a_sauvegarder : fonction (chemin) -> None
    nb_parametres : int
    """
    if modele == "logistique":
        scaler = StandardScaler().fit(X_tr)
        X_aug, masque_aug, y_aug = augmenter_avec_manquants(
            scaler.transform(X_tr).astype(np.float32), y_tr,
            n_copies=3, taux_max=7, valeur_manquante=0.0, graine=GRAINE)
        regression = LogisticRegression(C=config["C"], max_iter=1000, random_state=GRAINE).fit(
            np.concatenate([X_aug, masque_aug], axis=1), y_aug)
        donnees = {"modele": regression, "scaler": scaler}
        return (lambda X, p: predire_lot_logistique(X, p, donnees=donnees),
                lambda chemin: joblib.dump(donnees, chemin.with_suffix(".pkl")),
                int(regression.coef_.size + regression.intercept_.size))

    # MLP et FT : 10 % des personnes pour l'early stopping, avant toute augmentation
    X_app, X_arret, y_app, y_arret = train_test_split(
        X_tr, y_tr, test_size=PART_EARLY_STOPPING, stratify=y_tr, random_state=GRAINE)
    if modele == "mlp":
        X_app_std, moyennes, ecarts_types = mlp.standardiser(X_app, X_app)
        X_arret_std = (X_arret - moyennes) / ecarts_types
        reseau = mlp.entrainer_avec_early_stopping(
            X_app_std.astype(np.float32), y_app.astype(np.float32),
            X_arret_std.astype(np.float32), y_arret, nb_epochs=nb_epochs,
            dropout=config["dropout"], couches=tuple(config["couches"]),
        )
        donnees = {"modele": reseau, "moyennes": moyennes, "ecarts_types": ecarts_types}
        return (lambda X, p: predire_lot_mlp(donnees, X, p),
                lambda chemin: mlp.sauvegarder_modele(reseau, moyennes, ecarts_types, chemin),
                int(sum(t.numel() for t in reseau.parameters())))

    moyennes, ecarts_types = ft_pytorch.standardiser(X_app)
    X_aug, masque_aug, y_aug = augmenter_avec_manquants(
        X_app, y_app, n_copies=3, taux_max=7, valeur_manquante=0.0, graine=GRAINE)
    X_arret_aug, masque_arret_aug, y_arret_aug = augmenter_avec_manquants(
        X_arret, y_arret, n_copies=3, taux_max=7, valeur_manquante=0.0, graine=GRAINE)
    reseau, _ = ft_pytorch.entrainer_avec_early_stopping(
        "token_appris",
        ft_pytorch.preparer_entrees(X_aug, masque_aug, moyennes, ecarts_types), y_aug,
        ft_pytorch.preparer_entrees(X_arret_aug, masque_arret_aug, moyennes, ecarts_types),
        y_arret_aug, nb_epochs=nb_epochs, afficher=False, **config,
    )
    donnees = {"modele": reseau, "moyennes": moyennes, "ecarts_types": ecarts_types}
    return (lambda X, p: predire_lot_ft_pytorch(donnees, X, p),
            lambda chemin: ft_pytorch.sauvegarder_modele(reseau, moyennes, ecarts_types, chemin),
            ft_pytorch.compter_parametres(reseau))


def evaluer_configuration(modele, config, X, y, essai):
    """CV 5-folds d'une configuration : critere par fold et predictions hors fold."""
    kfold = StratifiedKFold(n_splits=NOMBRE_FOLDS, shuffle=True, random_state=GRAINE)
    folds = list(kfold.split(X, y))[:1] if essai else list(kfold.split(X, y))
    nom = nom_configuration(modele, config)

    critere_par_fold, complet = [], {"auc": [], "brier": [], "ece": []}
    probas_oof = np.zeros((len(NIVEAUX_MANQUANTS), len(X)), dtype=np.float32)
    indices_vus = []
    nb_parametres = None

    for num_fold, (idx_tr, idx_val) in enumerate(folds, start=1):
        predire, sauvegarder, nb_parametres = entrainer_fold(
            modele, config, X[idx_tr], y[idx_tr], nb_epochs=3 if essai else 100)
        if not essai:
            DOSSIER_MODELES.mkdir(parents=True, exist_ok=True)
            sauvegarder(DOSSIER_MODELES / f"{nom}_fold_{num_fold}.pt")

        X_val, y_val = X[idx_val], y[idx_val]
        briers = []
        for i, k in enumerate(NIVEAUX_MANQUANTS):
            presents = tirer_masques_fixes(len(X_val), k, graine=GRAINE + 100 * num_fold + k)
            probas = predire(X_val, presents)
            probas_oof[i, idx_val] = probas
            metriques = calculer_metriques(y_val, probas)
            briers.append(metriques["brier"])
            if k == 0:
                for cle in complet:
                    complet[cle].append(metriques[cle])
        critere_par_fold.append(float(np.mean(briers)))
        indices_vus.append(idx_val)

    vus = np.concatenate(indices_vus)
    risque_moyen = [float(probas_oof[i, vus].mean()) for i in range(len(NIVEAUX_MANQUANTS))]
    return {
        "config": config,
        "parametres": nb_parametres,
        "critere_par_fold": critere_par_fold,
        "critere": float(np.mean(critere_par_fold)),
        "fold_complet": {cle: float(np.mean(v)) for cle, v in complet.items()},
        "risque_moyen_hors_fold": risque_moyen,
        "derive_risque": (risque_moyen[-1] - risque_moyen[0]) / risque_moyen[0],
    }


def choisir(resultats):
    """Applique la regle de choix (docstring du module). Renvoie le nom retenu et le detail."""
    gardees = {nom: r for nom, r in resultats.items() if abs(r["derive_risque"]) <= DERIVE_MAX}
    if not gardees:
        return None, {"ecartees_par_derive": sorted(resultats),
                      "raison": "toutes les configurations derivent de plus de 5 %"}
    meilleure = min(gardees, key=lambda nom: gardees[nom]["critere"])
    reference = np.array(gardees[meilleure]["critere_par_fold"])

    equivalentes = {}
    for nom, r in gardees.items():
        ecarts = np.array(r["critere_par_fold"]) - reference
        erreur_type = ecarts.std(ddof=1) / np.sqrt(len(ecarts)) if len(ecarts) > 1 else 0.0
        if nom == meilleure or ecarts.mean() < erreur_type:
            equivalentes[nom] = {"ecart_moyen": float(ecarts.mean()),
                                 "erreur_type": float(erreur_type)}
    retenue = min(equivalentes,
                  key=lambda nom: (gardees[nom]["parametres"], gardees[nom]["critere"]))
    return retenue, {
        "ecartees_par_derive": sorted(set(resultats) - set(gardees)),
        "meilleure_au_critere": meilleure,
        "equivalentes": equivalentes,
        "retenue": retenue,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--modele", choices=sorted(GRILLES), required=True)
    parser.add_argument("--essai", action="store_true",
                        help="1 fold, 3 epochs, 2 configurations, 3000 personnes")
    arguments = parser.parse_args()
    modele, essai = arguments.modele, arguments.essai

    X, y = charger(CHEMIN_TRAIN)
    grille = GRILLES[modele]
    if essai:
        indices = np.random.default_rng(GRAINE).choice(len(X), size=min(3000, len(X)),
                                                       replace=False)
        X, y, grille = X[indices], y[indices], grille[:2]

    chemin_sortie = DOSSIER_SORTIE / f"reglage_{modele}.json"
    resultats = {}
    if chemin_sortie.exists() and not essai:
        resultats = json.load(open(chemin_sortie))["configurations"]
        print(f"Reprise : {len(resultats)} configuration(s) deja faite(s)")

    for config in grille:
        nom = nom_configuration(modele, config)
        if nom in resultats:
            continue
        debut = time.time()
        resultats[nom] = evaluer_configuration(modele, config, X, y, essai)
        r = resultats[nom]
        print(f"{nom:22s} critere {r['critere']:.4f} | derive {100 * r['derive_risque']:+.1f} %"
              f" | {r['parametres']} param. | {(time.time() - debut) / 60:.1f} min")
        if not essai:
            DOSSIER_SORTIE.mkdir(parents=True, exist_ok=True)
            with open(chemin_sortie, "w") as fichier:
                json.dump({"configurations": resultats}, fichier, indent=2)

    retenue, detail = choisir(resultats)
    print(f"\nEcartees (derive > 5 %) : {detail.get('ecartees_par_derive')}")
    print(f"Meilleure au critere : {detail.get('meilleure_au_critere')}")
    print(f"Equivalentes : {list(detail.get('equivalentes', {}))}")
    print(f"Retenue (moins de parametres parmi les equivalentes, puis critere) : {retenue}")

    if essai:
        print("\nEssai termine : rien n'est enregistre.")
        return
    with open(chemin_sortie, "w") as fichier:
        json.dump({"configurations": resultats, "choix": detail}, fichier, indent=2)
    print(f"\nResultats dans {chemin_sortie}, modeles dans {DOSSIER_MODELES}/")


if __name__ == "__main__":
    main()