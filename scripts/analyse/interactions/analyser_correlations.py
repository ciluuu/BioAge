"""Liens entre biomarqueurs : correlations et part de chaque biomarqueur predictible par les autres.

Une correlation est un lien entre les entrees (deux biomarqueurs varient ensemble).
Ce n'est pas une interaction (l'effet d'un biomarqueur sur le risque depend d'un autre),
etudiee dans analyser_interactions_logistique.py.

Sur NHANES III (train), bilans complets :
    - correlation de Spearman entre les 9 biomarqueurs et l'age (robuste aux valeurs extremes) ;
    - R2 hors fold de chaque biomarqueur predit par les 8 autres, l'age et le sexe
      (regression lineaire, memes 5 folds que le reste du projet). Un R2 proche de 0 veut dire
      qu'un biomarqueur manquant ne se devine pas a partir des autres : l'imputation donne
      alors une marge large.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import spearmanr
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).parents[3]))
from scripts.analyse.fiabilite.analyser_fiabilite import CHEMIN_TRAIN, GRAINE, charger
from src.prediction.prediction_lot import BIOMARQUEURS

DOSSIER = Path("results/interactions")
NOMS = ["âge", "albumine", "créatinine", "glucose", "CRP", "lymphocytes", "VGM", "IDR", "PAL", "leucocytes"]
PALETTE = LinearSegmentedColormap.from_list("bleu_rouge", ["#257de0", "#efefef", "#ec4647"])


def r2_hors_fold(X, y):
    """R2 hors fold de chaque biomarqueur predit par les autres variables."""
    kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=GRAINE)
    resultats = {}
    for j, bio in enumerate(BIOMARQUEURS):
        colonne = 2 + j
        autres = [c for c in range(X.shape[1]) if c != colonne]
        predit = np.zeros(len(X))
        for idx_tr, idx_val in kfold.split(X, y):
            modele = LinearRegression().fit(X[idx_tr][:, autres], X[idx_tr, colonne])
            predit[idx_val] = modele.predict(X[idx_val][:, autres])
        resultats[bio] = float(r2_score(X[:, colonne], predit))
    return resultats


def tracer(matrice, chemin):
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    sans_diagonale = matrice.copy()
    np.fill_diagonal(sans_diagonale, np.nan)              # la diagonale (1) n'apporte rien
    palette = PALETTE.copy()
    palette.set_bad("#ffffff")
    image = ax.imshow(sans_diagonale, cmap=palette, vmin=-1, vmax=1)
    ax.set_xticks(range(len(NOMS)), NOMS, rotation=45, ha="right")
    ax.set_yticks(range(len(NOMS)), NOMS)
    for i in range(len(NOMS)):
        for j in range(len(NOMS)):
            if i != j:
                ax.text(j, i, f"{matrice[i, j]:.2f}".replace(".", ","), ha="center", va="center",
                        fontsize=7, color="#1f1f1f")
    ax.set_title("Corrélations entre l'âge et les biomarqueurs (NHANES III)")
    fig.colorbar(image, ax=ax, shrink=0.8, label="corrélation (de Spearman, sur les rangs)")
    fig.tight_layout()
    fig.savefig(chemin, dpi=150)
    plt.close(fig)


def main():
    X, y = charger(CHEMIN_TRAIN)
    colonnes = [0] + list(range(2, 11))                     # age + 9 biomarqueurs
    matrice = spearmanr(X[:, colonnes]).statistic
    r2 = r2_hors_fold(X, y)

    paires = sorted(((abs(matrice[i, j]), NOMS[i], NOMS[j], float(matrice[i, j]))
                     for i in range(len(NOMS)) for j in range(i + 1, len(NOMS))), reverse=True)
    print("Paires les plus correlees (Spearman) :")
    for _, a, b, rho in paires[:8]:
        print(f"  {a:12s} - {b:12s} {rho:+.2f}")
    print("\nR2 hors fold de chaque biomarqueur predit par les 8 autres, l'age et le sexe :")
    for bio, valeur in sorted(r2.items(), key=lambda kv: -kv[1]):
        print(f"  {bio:20s} {valeur:.2f}")

    DOSSIER.mkdir(parents=True, exist_ok=True)
    tracer(matrice, DOSSIER / "correlations.png")
    with open(DOSSIER / "correlations.json", "w") as fichier:
        json.dump({"variables": NOMS, "spearman": matrice.tolist(), "r2_hors_fold": r2,
                   "paires_triees": [{"a": a, "b": b, "spearman": rho} for _, a, b, rho in paires]},
                  fichier, indent=2)
    print(f"\nResultats dans {DOSSIER / 'correlations.json'} et {DOSSIER / 'correlations.png'}")


if __name__ == "__main__":
    main()