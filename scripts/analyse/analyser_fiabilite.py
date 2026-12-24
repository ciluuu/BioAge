"""Analyse de la fiabilite des predictions selon le nombre de biomarqueurs.

Pour chaque nombre de biomarqueurs manquants (0 a 7), on masque le jeu de
test et on mesure l'AUC des 4 modeles. On trace une courbe par modele.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

# Permet d'importer src/ depuis scripts/analyse/
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.mlp.mlp import charger_modele as charger_modele_mlp, predire_probas
from src.logistique.logistique import _charger_modele as charger_modele_log
from src.ft_transformer.ft_transformer import charger_modele_ft
from src.tabpfn.tabpfn import charger_modele_tabpfn

# --- Constantes ---------------------------------------------------------------

GRAINE = 42
CHEMIN_TEST = Path("data/processed/test.csv")
CHEMIN_SORTIE = Path("results/fiabilite")
CHEMIN_SORTIE.mkdir(parents=True, exist_ok=True)

BIOMARQUEURS = [
    "albumine_g_L", "creatinine_umol_L", "glucose_mmol_L",
    "crp_mg_L", "lymphocytes_pct", "vgm_fL",
    "idr_pct", "pal_U_L", "leucocytes_1000_uL",
]

NB_BIOMARQUEURS = 9
NB_FEATURES = 11
NIVEAUX_MANQUANTS = list(range(0, 8))    # 0 a 7 biomarqueurs masques
NB_REPETITIONS = 5                       # on moyenne l'AUC sur 5 tirages


# --- Donnees ------------------------------------------------------------------


def charger_test():
    """Charge le jeu de test et applique log1p sur la CRP (comme a l'entrainement).

    Returns
    -------
    X : ndarray de forme (n, 11)
        Colonnes 0 = age, 1 = est_femme, 2..10 = les 9 biomarqueurs (CRP en log1p).
    y : ndarray de forme (n,)
        Cible binaire deces_10_ans.
    """
    df = pd.read_csv(CHEMIN_TEST).copy()
    df["crp_mg_L"] = np.log1p(df["crp_mg_L"])
    colonnes = ["age", "est_femme"] + BIOMARQUEURS
    X = df[colonnes].to_numpy(dtype=np.float32)
    y = df["deces_10_ans"].to_numpy(dtype=int)
    return X, y


# --- Masquage -----------------------------------------------------------------


def tirer_masques_fixes(n_lignes, n_manquants, graine):
    """Tire un masque par ligne avec exactement n_manquants biomarqueurs masques.

    Parameters
    ----------
    n_lignes : int
    n_manquants : int
        Nombre de biomarqueurs a masquer (0 a 7).
    graine : int

    Returns
    -------
    presents : ndarray de forme (n_lignes, 9), valeurs 0 ou 1.
    """
    rng = np.random.default_rng(graine)
    presents = np.ones((n_lignes, NB_BIOMARQUEURS), dtype=np.float32)
    if n_manquants == 0:
        return presents
    for i in range(n_lignes):
        idx = rng.choice(NB_BIOMARQUEURS, size=n_manquants, replace=False)
        presents[i, idx] = 0.0
    return presents


# --- Prediction par modele (batch) -------------------------------------------


def predire_logistique_batch(X, presents):
    """Prediction logistique vectorisee sur tout le jeu de test."""
    donnees = charger_modele_log()
    modele, scaler = donnees["modele"], donnees["scaler"]
    masque = np.ones((len(X), NB_FEATURES), dtype=np.float32)
    masque[:, 2:] = presents
    X_std = scaler.transform(X).astype(np.float32) * masque
    X_concat = np.concatenate([X_std, masque], axis=1)
    return modele.predict_proba(X_concat)[:, 1]


def predire_mlp_batch(donnees_modele, X, presents):
    """Prediction MLP vectorisee sur tout le jeu de test."""
    masque = np.ones((len(X), NB_FEATURES), dtype=np.float32)
    masque[:, 2:] = presents
    moyennes = donnees_modele["moyennes"]
    ecarts_types = donnees_modele["ecarts_types"]
    X_std = ((X - moyennes) / ecarts_types).astype(np.float32) * masque
    X_concat = np.concatenate([X_std, masque], axis=1).astype(np.float32)
    return predire_probas(donnees_modele["modele"], X_concat)


def _moyennes_train_ft():
    """Moyennes des biomarqueurs sur le train, CRP en log1p."""
    train = pd.read_csv("data/processed/train.csv").copy()
    train["crp_mg_L"] = np.log1p(train["crp_mg_L"])
    return train[BIOMARQUEURS].mean()


def predire_ft_batch(modele, X, presents, moyennes_bio):
    """Prediction FT-Transformer sur tout le jeu de test."""
    donnees = {"age": X[:, 0], "est_femme": X[:, 1].astype(int)}
    for j, bio in enumerate(BIOMARQUEURS):
        valeurs = X[:, 2 + j].copy()
        present = presents[:, j]
        valeurs = np.where(present == 1.0, valeurs, moyennes_bio[bio])
        donnees[bio] = valeurs
        donnees[f"manquant_{bio}"] = (1 - present).astype(int)
    df = pd.DataFrame(donnees)
    preds = modele.predict(df)
    colonne = next(
        c for c in preds.columns
        if c.endswith("_1_probability") or c == "1_probability"
    )
    return preds[colonne].to_numpy()


def predire_tabpfn_batch(modele, X, presents):
    """Prediction TabPFN sur tout le jeu de test (NaN pour les manquants)."""
    X_avec_nan = X.copy()
    masque_bio = presents == 0.0                # (n, 9) True = manquant
    X_avec_nan[:, 2:][masque_bio] = np.nan
    return modele.predict_proba(X_avec_nan)[:, 1]


# --- Boucle principale --------------------------------------------------------


def auc_pour_niveau(predire_lot, X, y, n_manquants, nom_modele):
    """Calcule l'AUC moyenne pour un nombre de biomarqueurs manquants."""
    aucs = []
    for repetition in range(NB_REPETITIONS):
        presents = tirer_masques_fixes(len(X), n_manquants, graine=GRAINE + repetition)
        probas = predire_lot(X, presents)
        aucs.append(roc_auc_score(y, probas))
    moyenne = float(np.mean(aucs))
    ecart_type = float(np.std(aucs))
    print(f"  {nom_modele:15s} | {n_manquants} manquants | "
          f"AUC = {moyenne:.4f} ± {ecart_type:.4f}")
    return moyenne, ecart_type


def main():
    print("Chargement du jeu de test...")
    X, y = charger_test()
    print(f"Jeu de test : {len(X)} personnes, {y.mean():.1%} de deces a 10 ans\n")

    print("Chargement des 4 modeles...")
    modele_mlp = charger_modele_mlp()
    modele_ft = charger_modele_ft()
    modele_tabpfn = charger_modele_tabpfn()
    moyennes_bio_ft = _moyennes_train_ft()
    print("Modeles charges.\n")

    predicteurs = {
        "logistique": lambda X, p: predire_logistique_batch(X, p),
        "mlp": lambda X, p: predire_mlp_batch(modele_mlp, X, p),
        "ft_transformer": lambda X, p: predire_ft_batch(modele_ft, X, p, moyennes_bio_ft),
        "tabpfn": lambda X, p: predire_tabpfn_batch(modele_tabpfn, X, p),
    }

    resultats = {nom: {"moyenne": [], "ecart_type": []} for nom in predicteurs}
    for n_manquants in NIVEAUX_MANQUANTS:
        print(f"\n--- {n_manquants} biomarqueur(s) manquant(s) ---")
        for nom, predire_lot in predicteurs.items():
            moyenne, ecart_type = auc_pour_niveau(predire_lot, X, y, n_manquants, nom)
            resultats[nom]["moyenne"].append(moyenne)
            resultats[nom]["ecart_type"].append(ecart_type)

    chemin_json = CHEMIN_SORTIE / "auc_vs_manquants.json"
    with open(chemin_json, "w") as fichier:
        json.dump({
            "niveaux_manquants": NIVEAUX_MANQUANTS,
            "resultats": resultats,
        }, fichier, indent=2)
    print(f"\nResultats sauvegardes dans {chemin_json}")

    tracer_figure(resultats)


# --- Figure -------------------------------------------------------------------


def tracer_figure(resultats):
    """Trace l'AUC en fonction du nombre de biomarqueurs disponibles."""
    biomarqueurs_dispo = [NB_BIOMARQUEURS - n for n in NIVEAUX_MANQUANTS]

    couleurs = {
        "logistique": "#1f77b4",
        "mlp": "#ff7f0e",
        "ft_transformer": "#2ca02c",
        "tabpfn": "#d62728",
    }

    fig, ax = plt.subplots(figsize=(9, 6))
    for nom, scores in resultats.items():
        moyennes = np.array(scores["moyenne"])
        ecarts = np.array(scores["ecart_type"])
        ax.plot(biomarqueurs_dispo, moyennes, marker="o", label=nom,
                color=couleurs[nom], linewidth=2)
        ax.fill_between(biomarqueurs_dispo,
                        moyennes - ecarts, moyennes + ecarts,
                        color=couleurs[nom], alpha=0.15)

    ax.set_xlabel("Nombre de biomarqueurs disponibles")
    ax.set_ylabel("AUC (test NHANES IV)")
    ax.set_title("Robustesse des 4 modeles aux biomarqueurs manquants")
    ax.invert_xaxis()        # de 9 (complet) a 2 (minimum)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()

    chemin_png = CHEMIN_SORTIE / "auc_vs_manquants.png"
    fig.savefig(chemin_png, dpi=120)
    plt.close(fig)
    print(f"Figure ecrite : {chemin_png}")


if __name__ == "__main__":
    main()