"""Les bits de masque servent-ils ? Logistique et MLP sans signal "manquant".

C'est le meme test que la representation "moyenne seule" du FT-Transformer, applique
a la logistique et au MLP. On reprend la configuration retenue par le reglage, avec la
meme recette, les memes folds et les memes masques, mais les bits de masque sont caches
(toujours a 1), a l'entrainement comme a la prediction. Le modele voit alors un
biomarqueur absent comme une valeur egale a la moyenne.

Comparaison appariee, fold par fold, avec la version normale (results/reglage/) :
meme critere (Brier moyen sur 0 a 7 biomarqueurs manquants) et meme derive du risque
moyen hors fold. Le test NHANES IV n'est pas utilise.
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from scripts.analyse.fiabilite.analyser_fiabilite import (
    CHEMIN_TRAIN, GRAINE, NIVEAUX_MANQUANTS, calculer_metriques, charger, tirer_masques_fixes,
)
from src.masquage.masquage import augmenter_avec_manquants
from src.mlp import mlp
from src.prediction.prediction_lot import construire_masque

CHEMIN_SORTIE = Path("results/reglage/sans_masque.json")
NOMBRE_FOLDS = 5
PART_EARLY_STOPPING = 0.1
MODELES = {"logistique": "reglage_logistique.json", "mlp": "reglage_mlp.json"}


def charger_reglage(nom_modele):
    """Configuration retenue et resultats de la version normale (avec bits de masque)."""
    with open(Path("results/reglage") / MODELES[nom_modele]) as fichier:
        reglage = json.load(fichier)
    return reglage["configurations"][reglage["choix"]["retenue"]]


def entree_sans_masque(X_std, presents):
    """Valeurs centrees-reduites a 0 si manquantes, bits de masque caches (a 1)."""
    masque = construire_masque(presents)
    return np.concatenate([X_std * masque, np.ones_like(masque)], axis=1).astype(np.float32)


def entrainer_fold(nom_modele, config, X_tr, y_tr):
    """Entraine le modele sans bits de masque ; renvoie une fonction (X, presents) -> probas."""
    if nom_modele == "logistique":
        scaler = StandardScaler().fit(X_tr)
        X_aug, masque_aug, y_aug = augmenter_avec_manquants(
            scaler.transform(X_tr).astype(np.float32), y_tr,
            n_copies=3, taux_max=7, valeur_manquante=0.0, graine=GRAINE)
        regression = LogisticRegression(C=config["C"], max_iter=1000, random_state=GRAINE).fit(
            np.concatenate([X_aug, np.ones_like(masque_aug)], axis=1), y_aug)
        return lambda X, p: regression.predict_proba(
            entree_sans_masque(scaler.transform(X).astype(np.float32), p))[:, 1]

    X_app, X_arret, y_app, y_arret = train_test_split(
        X_tr, y_tr, test_size=PART_EARLY_STOPPING, stratify=y_tr, random_state=GRAINE)
    X_app_std, moyennes, ecarts_types = mlp.standardiser(X_app, X_app)
    reseau = mlp.entrainer_avec_early_stopping(
        X_app_std.astype(np.float32), y_app.astype(np.float32),
        ((X_arret - moyennes) / ecarts_types).astype(np.float32), y_arret,
        dropout=config["dropout"], couches=tuple(config["couches"]), cacher_masque=True,
    )
    return lambda X, p: mlp.predire_probas(
        reseau, entree_sans_masque(((X - moyennes) / ecarts_types).astype(np.float32), p))


def evaluer(nom_modele, config, X, y):
    """CV 5-folds sans bits de masque : critere par fold et risque moyen hors fold."""
    kfold = StratifiedKFold(n_splits=NOMBRE_FOLDS, shuffle=True, random_state=GRAINE)
    critere_par_fold = []
    probas_oof = np.zeros((len(NIVEAUX_MANQUANTS), len(X)), dtype=np.float32)
    for num_fold, (idx_tr, idx_val) in enumerate(kfold.split(X, y), start=1):
        predire = entrainer_fold(nom_modele, config, X[idx_tr], y[idx_tr])
        X_val, y_val = X[idx_val], y[idx_val]
        briers = []
        for i, k in enumerate(NIVEAUX_MANQUANTS):
            presents = tirer_masques_fixes(len(X_val), k, graine=GRAINE + 100 * num_fold + k)
            probas = predire(X_val, presents)
            probas_oof[i, idx_val] = probas
            briers.append(calculer_metriques(y_val, probas)["brier"])
        critere_par_fold.append(float(np.mean(briers)))
        print(f"  {nom_modele}, fold {num_fold} : critere {critere_par_fold[-1]:.4f}")
    risque_moyen = [float(p.mean()) for p in probas_oof]
    return {
        "critere_par_fold": critere_par_fold,
        "critere": float(np.mean(critere_par_fold)),
        "risque_moyen_hors_fold": risque_moyen,
        "derive_risque": (risque_moyen[-1] - risque_moyen[0]) / risque_moyen[0],
    }


def main():
    X, y = charger(CHEMIN_TRAIN)
    resultats = {}
    for nom_modele in MODELES:
        normal = charger_reglage(nom_modele)
        sans = evaluer(nom_modele, normal["config"], X, y)
        ecarts = np.array(sans["critere_par_fold"]) - np.array(normal["critere_par_fold"])
        resultats[nom_modele] = {
            "config": normal["config"],
            "avec_masque": {"critere": normal["critere"], "derive_risque": normal["derive_risque"]},
            "sans_masque": sans,
            "ecart_critere_moyen": float(ecarts.mean()),
            "erreur_type_ecart": float(ecarts.std(ddof=1) / np.sqrt(len(ecarts))),
            "folds_ou_le_masque_aide": int(np.sum(ecarts > 0)),
        }

    print("\n" + "-" * 86)
    print(f"{'modele':12s} {'critere avec / sans masque':>28s} {'derive avec / sans':>22s}"
          f" {'masque meilleur':>18s}")
    for nom, r in resultats.items():
        print(f"{nom:12s} {r['avec_masque']['critere']:>13.4f} / {r['sans_masque']['critere']:.4f}"
              f" {100 * r['avec_masque']['derive_risque']:>+10.1f} % / "
              f"{100 * r['sans_masque']['derive_risque']:+.1f} %"
              f" {r['folds_ou_le_masque_aide']:>12d} folds / 5")
    CHEMIN_SORTIE.parent.mkdir(parents=True, exist_ok=True)
    with open(CHEMIN_SORTIE, "w") as fichier:
        json.dump(resultats, fichier, indent=2)
    print(f"\nResultats dans {CHEMIN_SORTIE}")


if __name__ == "__main__":
    main()