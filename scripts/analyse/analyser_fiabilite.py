"""Fiabilite des 4 modeles selon le nombre de biomarqueurs disponibles.

Pour chaque nombre de biomarqueurs manquants (0 a 7), on masque le test
NHANES IV (5 tirages, les memes masques pour les 4 modeles) et on mesure
AUC, Brier et ECE sur tout le test, puis separement chez les hommes et chez
les femmes. Les probabilites predites sont sauvegardees, pour calculer
d'autres metriques sans tout relancer.

On mesure aussi l'effet du sexe sur donnees completes : pour chaque personne,
on predit avec son sexe reel puis avec l'autre sexe, et on compare les ages.
Une logistique age + sexe entrainee sur NHANES III sert de reference.
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.conversion.conversion import risque_vers_age_biologique
from src.evaluation import ece
from src.ft_transformer.ft_transformer import charger_modele_ft
from src.mlp.mlp import charger_modele as charger_modele_mlp
from src.prediction.prediction_lot import (
    BIOMARQUEURS, moyennes_train_bio, predire_lot_ft,
    predire_lot_logistique, predire_lot_mlp, predire_lot_tabpfn,
)
from src.tabpfn.tabpfn import charger_modele_tabpfn

GRAINE = 42
CHEMIN_TRAIN = Path("data/processed/train.csv")
CHEMIN_TEST = Path("data/processed/test.csv")
CHEMIN_SORTIE = Path("results/fiabilite")
NB_BIOMARQUEURS = 9
NIVEAUX_MANQUANTS = list(range(0, 8))
NB_REPETITIONS = 5
METRIQUES = ("auc", "brier", "ece")
COULEURS = {"logistique": "#1f77b4", "mlp": "#ff7f0e",
            "ft_transformer": "#2ca02c", "tabpfn": "#d62728"}


def charger(chemin):
    """Charge un CSV, CRP en log1p, renvoie X (n, 11) et y."""
    df = pd.read_csv(chemin)
    df["crp_mg_L"] = np.log1p(df["crp_mg_L"])
    X = df[["age", "est_femme"] + BIOMARQUEURS].to_numpy(dtype=np.float32)
    y = df["deces_10_ans"].to_numpy(dtype=int)
    return X, y


def tirer_masques_fixes(n_lignes, n_manquants, graine):
    """Masque (n_lignes, 9) avec exactement n_manquants biomarqueurs absents par ligne."""
    rng = np.random.default_rng(graine)
    presents = np.ones((n_lignes, NB_BIOMARQUEURS), dtype=np.float32)
    if n_manquants == 0:
        return presents
    for i in range(n_lignes):
        idx = rng.choice(NB_BIOMARQUEURS, size=n_manquants, replace=False)
        presents[i, idx] = 0.0
    return presents


def calculer_metriques(y, probas):
    """AUC, Brier et ECE (10 tranches)."""
    return {
        "auc": float(roc_auc_score(y, probas)),
        "brier": float(brier_score_loss(y, probas)),
        "ece": float(ece(y, probas, n_bins=10)),
    }


def ages_depuis_risques(risques):
    """Convertit un tableau de risques en ages biologiques."""
    return np.array([risque_vers_age_biologique(float(r)) for r in risques])


def predire_tous_niveaux(predicteurs, X, y):
    """Probas des 4 modeles pour chaque niveau de masquage et chaque tirage.

    Returns
    -------
    dict
        nom du modele -> ndarray (nb niveaux, NB_REPETITIONS, n).
    """
    probas = {nom: np.zeros((len(NIVEAUX_MANQUANTS), NB_REPETITIONS, len(X)), dtype=np.float32)
              for nom in predicteurs}
    for i, k in enumerate(NIVEAUX_MANQUANTS):
        print(f"\n--- {k} biomarqueur(s) manquant(s) ---")
        for r in range(NB_REPETITIONS):
            presents = tirer_masques_fixes(len(X), k, graine=GRAINE + r)
            for nom, predire_lot in predicteurs.items():
                probas[nom][i, r] = predire_lot(X, presents)
        for nom in predicteurs:
            aucs = [roc_auc_score(y, probas[nom][i, r]) for r in range(NB_REPETITIONS)]
            print(f"  {nom:15s} | AUC = {np.mean(aucs):.4f} +/- {np.std(aucs):.4f}")
    return probas


def resumer_metriques(probas, y, est_femme):
    """Moyenne et ecart-type (sur les tirages) de chaque metrique, par groupe.

    Returns
    -------
    dict
        groupe ('tous', 'homme', 'femme') -> modele -> metrique -> {moyenne, ecart_type}.
    """
    groupes = {"tous": np.ones(len(y), dtype=bool), "homme": est_femme == 0, "femme": est_femme == 1}
    resultats = {}
    for groupe, selection in groupes.items():
        resultats[groupe] = {}
        for nom, p in probas.items():
            scores = {m: np.zeros((len(NIVEAUX_MANQUANTS), NB_REPETITIONS)) for m in METRIQUES}
            for i in range(len(NIVEAUX_MANQUANTS)):
                for r in range(NB_REPETITIONS):
                    valeurs = calculer_metriques(y[selection], p[i, r][selection])
                    for m in METRIQUES:
                        scores[m][i, r] = valeurs[m]
            resultats[groupe][nom] = {
                m: {"moyenne": scores[m].mean(axis=1).tolist(),
                    "ecart_type": scores[m].std(axis=1).tolist()}
                for m in METRIQUES
            }
    return resultats


def ecart_femme_homme(predire_lot, X, probas_originales):
    """Age(femme) - age(homme) pour chaque personne, donnees completes.

    On predit une seconde fois en inversant le sexe ; probas_originales sont
    les predictions avec le sexe reel.
    """
    presents = np.ones((len(X), NB_BIOMARQUEURS), dtype=np.float32)
    X_inverse = X.copy()
    X_inverse[:, 1] = 1 - X_inverse[:, 1]
    ages_originaux = ages_depuis_risques(probas_originales)
    ages_inverses = ages_depuis_risques(predire_lot(X_inverse, presents))
    est_femme = X[:, 1] == 1
    ecarts = np.where(est_femme, ages_originaux - ages_inverses, ages_inverses - ages_originaux)
    return {"ecart_moyen_ans": float(ecarts.mean()), "ecart_median_ans": float(np.median(ecarts))}


def construire_reference_age_sexe(X_train, y_train):
    """Logistique age + sexe sur NHANES III : effet du sexe tire des donnees."""
    colonnes = [0, 1]
    scaler = StandardScaler().fit(X_train[:, colonnes])
    modele = LogisticRegression(max_iter=1000, random_state=GRAINE).fit(
        scaler.transform(X_train[:, colonnes]), y_train
    )
    return lambda X, presents: modele.predict_proba(scaler.transform(X[:, colonnes]))[:, 1]


def tracer_metriques(resultats_tous):
    """AUC, Brier et ECE selon le nombre de biomarqueurs disponibles (tout le test)."""
    biomarqueurs_dispo = [NB_BIOMARQUEURS - k for k in NIVEAUX_MANQUANTS]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, metrique in zip(axes, METRIQUES):
        for nom, par_metrique in resultats_tous.items():
            moyennes = np.array(par_metrique[metrique]["moyenne"])
            ecarts = np.array(par_metrique[metrique]["ecart_type"])
            ax.plot(biomarqueurs_dispo, moyennes, marker="o", label=nom,
                    color=COULEURS[nom], linewidth=2)
            ax.fill_between(biomarqueurs_dispo, moyennes - ecarts, moyennes + ecarts,
                            color=COULEURS[nom], alpha=0.15)
        ax.set_title(metrique.upper())
        ax.set_xlabel("Nombre de biomarqueurs disponibles")
        ax.invert_xaxis()
        ax.grid(alpha=0.3)
    axes[0].legend()
    fig.suptitle("Metriques des 4 modeles selon le nombre de biomarqueurs disponibles (test NHANES IV)")
    fig.tight_layout()
    fig.savefig(CHEMIN_SORTIE / "metriques_vs_manquants.png", dpi=120)
    plt.close(fig)


def main():
    CHEMIN_SORTIE.mkdir(parents=True, exist_ok=True)
    X_train, y_train = charger(CHEMIN_TRAIN)
    X, y = charger(CHEMIN_TEST)
    est_femme = X[:, 1].astype(int)
    print(f"Test : {len(X)} personnes, {y.mean():.1%} de deces a 10 ans, {est_femme.mean():.0%} de femmes")

    print("\nChargement des 4 modeles...")
    donnees_mlp = charger_modele_mlp()
    modele_ft = charger_modele_ft()
    modele_tabpfn = charger_modele_tabpfn()
    moyennes_bio = moyennes_train_bio()
    predicteurs = {
        "logistique": predire_lot_logistique,
        "mlp": lambda X, p: predire_lot_mlp(donnees_mlp, X, p),
        "ft_transformer": lambda X, p: predire_lot_ft(modele_ft, X, p, moyennes_bio),
        "tabpfn": lambda X, p: predire_lot_tabpfn(modele_tabpfn, X, p),
    }

    probas = predire_tous_niveaux(predicteurs, X, y)
    np.savez_compressed(CHEMIN_SORTIE / "probas_vs_manquants.npz", y=y, est_femme=est_femme,
                        **{f"probas_{nom}": p for nom, p in probas.items()})

    metriques = resumer_metriques(probas, y, est_femme)

    print("\nEffet du sexe sur donnees completes (age femme - age homme)")
    effet_sexe = {}
    reference = construire_reference_age_sexe(X_train, y_train)
    presents_complets = np.ones((len(X), NB_BIOMARQUEURS), dtype=np.float32)
    effet_sexe["reference_age_sexe"] = ecart_femme_homme(
        reference, X, reference(X, presents_complets)
    )
    for nom, predire_lot in predicteurs.items():
        # probas[nom][0, 0] = predictions sur le test complet, sexe reel
        effet_sexe[nom] = ecart_femme_homme(predire_lot, X, probas[nom][0, 0])
    for nom, valeurs in effet_sexe.items():
        print(f"  {nom:20s} | moyen {valeurs['ecart_moyen_ans']:+5.1f} ans | "
              f"median {valeurs['ecart_median_ans']:+5.1f} ans")

    # 'resultats' garde le format de la premiere version (AUC, tout le test),
    # pour que scripts/analyse/tracer_auc_vs_manquants.py marche toujours
    sortie = {
        "niveaux_manquants": NIVEAUX_MANQUANTS,
        "resultats": {nom: metriques["tous"][nom]["auc"] for nom in predicteurs},
        "metriques": metriques,
        "effet_sexe": effet_sexe,
    }
    with open(CHEMIN_SORTIE / "auc_vs_manquants.json", "w") as fichier:
        json.dump(sortie, fichier, indent=2)
    tracer_metriques(metriques["tous"])
    print(f"\nResultats dans {CHEMIN_SORTIE}/ (auc_vs_manquants.json, "
          f"probas_vs_manquants.npz, metriques_vs_manquants.png)")


if __name__ == "__main__":
    main()