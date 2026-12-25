"""Figure de l'AUC selon le nombre de biomarqueurs disponibles, pour le rapport.

Relit results/fiabilite/auc_vs_manquants.json (pas besoin de relancer
analyser_fiabilite) et ajoute la reference 'age seul' : une logistique
entrainee sur l'age uniquement, comme dans entrainer_logistique.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

CHEMIN_RESULTATS = Path("results/fiabilite/auc_vs_manquants.json")
CHEMIN_FIGURE = Path("results/fiabilite/auc_vs_manquants_rapport.png")
GRAINE = 42
NB_BIOMARQUEURS = 9
COULEURS = {
    "logistique": "#1f77b4",
    "mlp": "#ff7f0e",
    "ft_transformer": "#2ca02c",
    "tabpfn": "#d62728",
}


def auc_age_seul():
    """AUC sur le test NHANES IV d'une logistique entrainee sur l'age seul."""
    train = pd.read_csv("data/processed/train.csv")
    test = pd.read_csv("data/processed/test.csv")
    scaler = StandardScaler().fit(train[["age"]])
    modele = LogisticRegression(max_iter=1000, random_state=GRAINE).fit(
        scaler.transform(train[["age"]]), train["deces_10_ans"]
    )
    probas = modele.predict_proba(scaler.transform(test[["age"]]))[:, 1]
    return float(roc_auc_score(test["deces_10_ans"], probas))


def main():
    with open(CHEMIN_RESULTATS) as fichier:
        donnees = json.load(fichier)
    biomarqueurs_dispo = [NB_BIOMARQUEURS - k for k in donnees["niveaux_manquants"]]
    reference = auc_age_seul()
    print(f"AUC age seul (test) : {reference:.4f}")

    fig, ax = plt.subplots(figsize=(9, 6))
    for nom, scores in donnees["resultats"].items():
        moyennes = np.array(scores["moyenne"])
        ecarts = np.array(scores["ecart_type"])
        ax.plot(biomarqueurs_dispo, moyennes, marker="o", label=nom,
                color=COULEURS[nom], linewidth=2)
        ax.fill_between(biomarqueurs_dispo, moyennes - ecarts, moyennes + ecarts,
                        color=COULEURS[nom], alpha=0.15)

    ax.axhline(reference, color="gray", linestyle="--", linewidth=1.5,
               label=f"age seul (AUC {reference:.3f})")
    ax.set_xlabel("Nombre de biomarqueurs disponibles")
    ax.set_ylabel("AUC (test NHANES IV)")
    ax.set_title("AUC des 4 modeles selon le nombre de biomarqueurs disponibles")
    ax.invert_xaxis()
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(CHEMIN_FIGURE, dpi=150)
    plt.close(fig)
    print(f"Figure ecrite : {CHEMIN_FIGURE}")


if __name__ == "__main__":
    main()