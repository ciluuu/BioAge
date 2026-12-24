"""Compare deux recettes de contexte pour TabPFN quand des biomarqueurs manquent.

- nan_natif : contexte de 5000 lignes completes (ancien modele)
- augmente  : contexte tire du jeu augmente (complet + 3 copies masquees)

Les deux modeles sont evalues sur les memes 2000 personnes du test NHANES IV
(tirage stratifie, graine fixe) avec les memes masques. Le but est de choisir
la recette de TabPFN, pas de comparer TabPFN aux autres modeles.
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.evaluation import ece
BIOMARQUEURS = [
    "albumine_g_L", "creatinine_umol_L", "glucose_mmol_L",
    "crp_mg_L", "lymphocytes_pct", "vgm_fL",
    "idr_pct", "pal_U_L", "leucocytes_1000_uL",
]


def predire_lot_tabpfn(modele, X, presents):
    """TabPFN : NaN a la place des biomarqueurs manquants."""
    X_nan = X.copy()
    X_nan[:, 2:][presents == 0] = np.nan
    return modele.predict_proba(X_nan)[:, 1]

GRAINE = 42
TAILLE_ECHANTILLON = 2000
NB_BIOMARQUEURS = 9
NIVEAUX_MANQUANTS = list(range(0, 8))
MODELES = {
    "nan_natif": Path("models/tabpfn_nan_natif.pkl"),
    "augmente": Path("models/tabpfn.pkl"),
}
CHEMIN_SORTIE = Path("results/tabpfn/comparaison_contextes.json")


def charger_echantillon_test():
    """2000 personnes du test, tirage stratifie sur le deces, CRP en log1p."""
    test = pd.read_csv("data/processed/test.csv")
    test["crp_mg_L"] = np.log1p(test["crp_mg_L"])
    echantillon, _ = train_test_split(
        test, train_size=TAILLE_ECHANTILLON,
        stratify=test["deces_10_ans"], random_state=GRAINE,
    )
    X = echantillon[["age", "est_femme"] + BIOMARQUEURS].to_numpy(dtype=np.float32)
    y = echantillon["deces_10_ans"].to_numpy()
    return X, y


def tirer_presents(n_lignes, n_manquants, rng):
    """Masque (n_lignes, 9) avec exactement n_manquants biomarqueurs absents par ligne."""
    presents = np.ones((n_lignes, NB_BIOMARQUEURS), dtype=np.float32)
    if n_manquants > 0:
        for i in range(n_lignes):
            idx = rng.choice(NB_BIOMARQUEURS, size=n_manquants, replace=False)
            presents[i, idx] = 0.0
    return presents


def main():
    X, y = charger_echantillon_test()
    print(f"Echantillon : {len(X)} personnes, {y.mean():.1%} de deces a 10 ans")
    modeles = {nom: joblib.load(chemin) for nom, chemin in MODELES.items()}

    # Memes masques pour les deux modeles
    rng = np.random.default_rng(GRAINE)
    masques = {k: tirer_presents(len(X), k, rng) for k in NIVEAUX_MANQUANTS}

    resultats = {nom: {"auc": [], "brier": [], "ece": []} for nom in modeles}
    for k in NIVEAUX_MANQUANTS:
        print(f"\n--- {k} biomarqueur(s) manquant(s) ---")
        for nom, modele in modeles.items():
            probas = predire_lot_tabpfn(modele, X, masques[k])
            auc = roc_auc_score(y, probas)
            brier = brier_score_loss(y, probas)
            ece_val = ece(y, probas, n_bins=10)
            resultats[nom]["auc"].append(float(auc))
            resultats[nom]["brier"].append(float(brier))
            resultats[nom]["ece"].append(float(ece_val))
            print(f"  {nom:10s} | AUC={auc:.4f}  Brier={brier:.4f}  ECE={ece_val:.4f}")

    CHEMIN_SORTIE.parent.mkdir(parents=True, exist_ok=True)
    with open(CHEMIN_SORTIE, "w") as fichier:
        json.dump({"niveaux_manquants": NIVEAUX_MANQUANTS,
                   "taille_echantillon": TAILLE_ECHANTILLON,
                   "resultats": resultats}, fichier, indent=2)
    print(f"\nResultats dans {CHEMIN_SORTIE}")


if __name__ == "__main__":
    main()