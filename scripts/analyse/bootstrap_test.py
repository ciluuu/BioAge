"""Bootstrap apparie sur le test NHANES IV : les ecarts entre modeles sont-ils reels ?

On tire au hasard, avec remise, des personnes du test (autant que le test en compte),
NB_BOOTSTRAP fois. A chaque tirage, on calcule AUC, Brier et ECE des 4 modeles sur
les MEMES personnes (bootstrap apparie), puis l'ecart de chaque modele a la reference.
L'intervalle a 95 % de cet ecart dit s'il est distinguable du hasard de l'echantillon.

Aucun modele n'est relance : les probabilites viennent de
results/fiabilite/probas_vs_manquants.npz (analyser_fiabilite.py). Deux situations :
9 biomarqueurs (test complet) et 2 biomarqueurs (7 manquants, 5 tirages de masques,
metrique moyennee sur les tirages).
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.evaluation import ece

CHEMIN_PROBAS = Path("results/fiabilite/probas_vs_manquants.npz")
CHEMIN_SORTIE = Path("results/fiabilite/bootstrap_test.json")
MODELES = ("logistique", "mlp", "ft_transformer", "tabpfn")
REFERENCE = "logistique"
NIVEAUX = {"9_biomarqueurs": 0, "2_biomarqueurs": 7}   # indice = nombre de manquants
NB_BOOTSTRAP = 2000
GRAINE = 42


def calculer_metriques(y, probas):
    """AUC, Brier et ECE (10 tranches), comme dans analyser_fiabilite.py."""
    return np.array([roc_auc_score(y, probas),
                     np.mean((probas - y) ** 2),
                     ece(y, probas, n_bins=10)])


def metriques_moyennes(y, probas_tirages, indices):
    """Metriques sur les personnes `indices`, moyennees sur les tirages de masques.

    Parameters
    ----------
    y : np.ndarray (n,)
    probas_tirages : np.ndarray (nb_tirages, n)
    indices : np.ndarray
        Personnes tirees (avec remise).
    """
    return np.mean([calculer_metriques(y[indices], p[indices]) for p in probas_tirages], axis=0)


def bootstrap_niveau(y, probas, niveau, generateur):
    """Ecarts (modele - reference) de AUC, Brier et ECE sur NB_BOOTSTRAP tirages.

    Returns
    -------
    dict
        modele -> tableau (NB_BOOTSTRAP, 3) des ecarts.
    """
    # a 0 manquant, les 5 tirages de masques sont identiques : un seul suffit
    tirages = {nom: probas[nom][niveau][:1] if niveau == 0 else probas[nom][niveau]
               for nom in MODELES}
    ecarts = {nom: np.zeros((NB_BOOTSTRAP, 3)) for nom in MODELES if nom != REFERENCE}
    for b in range(NB_BOOTSTRAP):
        indices = generateur.integers(0, len(y), size=len(y))
        reference = metriques_moyennes(y, tirages[REFERENCE], indices)
        for nom in ecarts:
            ecarts[nom][b] = metriques_moyennes(y, tirages[nom], indices) - reference
    return ecarts


def resumer(ecarts):
    """Ecart moyen, intervalle a 95 % et part des tirages ou la reference fait mieux.

    Pour l'AUC, la reference fait mieux si l'ecart est negatif ; pour le Brier et
    l'ECE (plus bas = mieux), si l'ecart est positif.
    """
    resume = {}
    for j, (metrique, signe) in enumerate((("auc", -1), ("brier", 1), ("ece", 1))):
        valeurs = ecarts[:, j]
        resume[metrique] = {
            "ecart_moyen": float(valeurs.mean()),
            "ic_bas": float(np.percentile(valeurs, 2.5)),
            "ic_haut": float(np.percentile(valeurs, 97.5)),
            "part_reference_meilleure": float(np.mean(signe * valeurs > 0)),
        }
    return resume


def main():
    sauvegarde = np.load(CHEMIN_PROBAS)
    y = sauvegarde["y"].astype(float)
    probas = {nom: sauvegarde[f"probas_{nom}"] for nom in MODELES}
    generateur = np.random.default_rng(GRAINE)

    resultats = {"reference": REFERENCE, "nb_bootstrap": NB_BOOTSTRAP, "niveaux": {}}
    for nom_niveau, niveau in NIVEAUX.items():
        print(f"\n=== {nom_niveau.replace('_', ' ')} : ecart au modele {REFERENCE} ===")
        ecarts = bootstrap_niveau(y, probas, niveau, generateur)
        resultats["niveaux"][nom_niveau] = {nom: resumer(e) for nom, e in ecarts.items()}
        for nom, resume in resultats["niveaux"][nom_niveau].items():
            lignes = [f"{m.upper():5s} {r['ecart_moyen']:+.4f} [{r['ic_bas']:+.4f} ; {r['ic_haut']:+.4f}]"
                      for m, r in resume.items()]
            print(f"  {nom:15s} | " + " | ".join(lignes))

    with open(CHEMIN_SORTIE, "w") as fichier:
        json.dump(resultats, fichier, indent=2)
    print(f"\nLecture : un intervalle qui ne contient pas 0 = ecart reel au seuil de 95 %.")
    print(f"Resultats dans {CHEMIN_SORTIE}")


if __name__ == "__main__":
    main()