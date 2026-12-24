"""Compare les 4 modeles finaux sur le test NHANES IV (donnees completes).

Calcule AUC, Brier et ECE, puis produit trois figures dans
results/comparaison_globale/ : diagramme de fiabilite, courbes ROC et
barres de metriques. Les predictions passent par src/prediction, comme
dans les analyses de fiabilite.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.evaluation import ece
from src.ft_transformer.ft_transformer import charger_modele_ft
from src.mlp.mlp import charger_modele as charger_modele_mlp
from src.prediction.prediction_lot import (
    BIOMARQUEURS, moyennes_train_bio, predire_lot_ft,
    predire_lot_logistique, predire_lot_mlp, predire_lot_tabpfn,
)
from src.tabpfn.tabpfn import charger_modele_tabpfn
from src.visualisation import (
    barres_comparaison_metriques, courbe_roc, reliability_diagram,
)

CHEMIN_SORTIE = Path("results/comparaison_globale")
NB_BIOMARQUEURS = 9


def charger_donnees_test():
    """Charge le test, applique log1p sur la CRP, renvoie X (n,11) et y."""
    test = pd.read_csv("data/processed/test.csv")
    test["crp_mg_L"] = np.log1p(test["crp_mg_L"])
    colonnes = ["age", "est_femme"] + BIOMARQUEURS
    X = test[colonnes].values.astype(np.float32)
    y = test["deces_10_ans"].values.astype(np.float32)
    return X, y


def calculer_metriques(probas, y_vrai):
    """Regroupe probas, cibles et metriques pour les fonctions de figures."""
    return {
        "probas": probas,
        "y_vrai": y_vrai,
        "auc": float(roc_auc_score(y_vrai, probas)),
        "brier": float(brier_score_loss(y_vrai, probas)),
        "ece": float(ece(y_vrai, probas, n_bins=10)),
    }


def sauvegarder_figure(figure, chemin):
    """Ecrit une figure matplotlib en PNG."""
    chemin.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(chemin, dpi=100)


def main():
    X_test, y_test = charger_donnees_test()
    print(f"Evaluation sur le test NHANES IV : {len(y_test)} personnes\n")

    # Test complet : tous les biomarqueurs sont presents
    presents = np.ones((len(X_test), NB_BIOMARQUEURS), dtype=np.float32)

    donnees_mlp = charger_modele_mlp()
    modele_ft = charger_modele_ft()
    modele_tabpfn = charger_modele_tabpfn()
    moyennes_bio = moyennes_train_bio()

    probas = {
        "Logistique": predire_lot_logistique(X_test, presents),
        "MLP": predire_lot_mlp(donnees_mlp, X_test, presents),
        "TabPFN": predire_lot_tabpfn(modele_tabpfn, X_test, presents),
        "FT-Transformer": predire_lot_ft(modele_ft, X_test, presents, moyennes_bio),
    }
    resultats = {nom: calculer_metriques(p, y_test) for nom, p in probas.items()}

    for nom, r in resultats.items():
        print(f"  {nom:15s}  AUC={r['auc']:.4f}  Brier={r['brier']:.4f}  ECE={r['ece']:.4f}")

    sauvegarder_figure(reliability_diagram(resultats),
                       CHEMIN_SORTIE / "reliability_diagram_4_modeles.png")
    sauvegarder_figure(courbe_roc(resultats),
                       CHEMIN_SORTIE / "courbes_roc_4_modeles.png")
    sauvegarder_figure(
        barres_comparaison_metriques(
            {nom: {"auc": r["auc"], "brier": r["brier"], "ece": r["ece"]}
             for nom, r in resultats.items()},
            ["auc", "brier", "ece"],
        ),
        CHEMIN_SORTIE / "barres_metriques_4_modeles.png",
    )
    print(f"\nFigures de comparaison sauvegardees dans {CHEMIN_SORTIE}/")


if __name__ == "__main__":
    main()