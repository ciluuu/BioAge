"""Écart d'âge entre femmes et hommes observé dans les données, sans modèle.

Dans chaque tranche d'âge, on calcule le taux de décès à 10 ans observé
chez les hommes et chez les femmes, puis on le convertit en âge avec la
formule de Gompertz de PhenoAge. L'écart femme - homme obtenu se compare
à l'effet du sexe trouvé par les modèles (test d'inversion du sexe).

Cet écart mesure l'effet total du sexe : il ne tient pas compte des
biomarqueurs, contrairement aux modèles. C'est un repère, pas une cible.
"""

import json
from pathlib import Path

import numpy as np

from scripts.analyse.fiabilite.analyser_fiabilite import charger

CHEMINS = {
    "nhanes3": Path("data/processed/train.csv"),
    "nhanes4": Path("data/processed/test.csv"),
}

TRANCHES = [(20, 30), (30, 40), (40, 50), (50, 60), (60, 70), (70, 80), (80, 91)]
MIN_DECES = 10  # en dessous, le taux observé est trop instable
N_BOOTSTRAP = 1000
GRAINE = 42
SORTIE = Path("results/coherence/ecart_sexe_observe.json")


def age_depuis_risque(risque):
    """Convertit un risque de décès à 10 ans en âge (formule PhenoAge).

    Parameters
    ----------
    risque : float ou np.ndarray
        Probabilité de décès à 10 ans, strictement entre 0 et 1.

    Returns
    -------
    float ou np.ndarray
        Âge correspondant, en années.
    """
    return 141.50 + np.log(-0.00553 * np.log(1 - risque)) / 0.09165


def ecart_femme_homme(age, femme, y):
    """Calcule l'écart d'âge femme - homme dans une tranche.

    Pour chaque sexe, on prend l'âge équivalent au taux de décès observé,
    moins l'âge moyen du groupe. On retire l'âge moyen car, dans une même
    tranche, hommes et femmes n'ont pas exactement le même âge moyen.

    Parameters
    ----------
    age : np.ndarray
        Âge civil des personnes de la tranche.
    femme : np.ndarray
        1 pour une femme, 0 pour un homme.
    y : np.ndarray
        1 si décès dans les 10 ans, 0 sinon.

    Returns
    -------
    float
        Écart femme - homme en années (négatif si les femmes sont plus
        jeunes), ou NaN si un taux vaut 0 ou 1.
    """
    avances = []
    for valeur in [1, 0]:
        groupe = femme == valeur
        taux = y[groupe].mean()
        if taux <= 0 or taux >= 1:
            return np.nan
        avances.append(age_depuis_risque(taux) - age[groupe].mean())
    return avances[0] - avances[1]


def analyser_tranche(age, femme, y, generateur):
    """Calcule l'écart dans une tranche et son intervalle bootstrap à 95 %.

    Le bootstrap tire avec remise séparément chez les hommes et chez les
    femmes, pour garder la même taille de groupe.

    Parameters
    ----------
    age, femme, y : np.ndarray
        Données de la tranche.
    generateur : np.random.Generator
        Générateur aléatoire.

    Returns
    -------
    dict
        Effectifs, décès, écart, écart-type bootstrap et bornes de
        l'intervalle.
    """
    indices_f = np.where(femme == 1)[0]
    indices_h = np.where(femme == 0)[0]

    ecarts = []
    for _ in range(N_BOOTSTRAP):
        tirage = np.concatenate([
            generateur.choice(indices_f, size=len(indices_f), replace=True),
            generateur.choice(indices_h, size=len(indices_h), replace=True),
        ])
        ecarts.append(ecart_femme_homme(age[tirage], femme[tirage], y[tirage]))
    ecarts = np.array(ecarts)
    ecarts = ecarts[~np.isnan(ecarts)]

    return {
        "n_femmes": int(len(indices_f)),
        "n_hommes": int(len(indices_h)),
        "deces_femmes": int(y[indices_f].sum()),
        "deces_hommes": int(y[indices_h].sum()),
        "ecart": float(ecart_femme_homme(age, femme, y)),
        "ecart_type": float(np.std(ecarts)),
        "ic_bas": float(np.percentile(ecarts, 2.5)),
        "ic_haut": float(np.percentile(ecarts, 97.5)),
    }


def analyser_jeu(chemin, generateur):
    """Analyse toutes les tranches d'un jeu de données.

    Parameters
    ----------
    chemin : str
        Chemin du CSV.
    generateur : np.random.Generator
        Générateur aléatoire.

    Returns
    -------
    dict
        Résultats par tranche et moyenne pondérée par la précision.

    Notes
    -----
    Chaque tranche pèse 1 / écart-type² : une tranche avec peu de décès
    (écart très incertain) compte moins qu'une tranche avec beaucoup de
    décès. Un poids par effectif donnerait trop de place aux tranches
    jeunes, nombreuses mais avec très peu de décès.
    """
    X, y = charger(chemin)
    age = X[:, 0]
    femme = X[:, 1].astype(int)

    resultats = {}
    for debut, fin in TRANCHES:
        dans_tranche = (age >= debut) & (age < fin)
        a, f, d = age[dans_tranche], femme[dans_tranche], y[dans_tranche]
        nom = f"{debut}-{fin - 1}"

        if d[f == 1].sum() < MIN_DECES or d[f == 0].sum() < MIN_DECES:
            resultats[nom] = {"ignoree": "trop peu de décès"}
            continue
        resultats[nom] = analyser_tranche(a, f, d, generateur)

    gardees = [r for r in resultats.values() if "ecart" in r]
    poids = np.array([1 / r["ecart_type"] ** 2 for r in gardees])
    ecarts = np.array([r["ecart"] for r in gardees])
    moyenne = float(np.sum(poids * ecarts) / np.sum(poids))
    erreur = float(1 / np.sqrt(np.sum(poids)))

    return {
        "tranches": resultats,
        "moyenne_ponderee": moyenne,
        "ic_bas": moyenne - 1.96 * erreur,
        "ic_haut": moyenne + 1.96 * erreur,
    }


def afficher(nom_jeu, resultats):
    """Affiche le tableau des résultats d'un jeu de données."""
    print(f"\n{nom_jeu}")
    print(f"  {'tranche':8s} {'n F/H':>12s} {'décès F/H':>12s} {'écart F-H':>10s}  IC 95 %")
    for tranche, r in resultats["tranches"].items():
        if "ignoree" in r:
            print(f"  {tranche:8s} ignorée ({r['ignoree']})")
            continue
        effectifs = f"{r['n_femmes']}/{r['n_hommes']}"
        deces = f"{r['deces_femmes']}/{r['deces_hommes']}"
        print(f"  {tranche:8s} {effectifs:>12s} {deces:>12s} {r['ecart']:>10.1f}"
              f"  [{r['ic_bas']:.1f} ; {r['ic_haut']:.1f}]")
    print(f"  moyenne pondérée par la précision : {resultats['moyenne_ponderee']:.1f} ans"
          f"  [{resultats['ic_bas']:.1f} ; {resultats['ic_haut']:.1f}]")


def main():
    generateur = np.random.default_rng(GRAINE)
    tous = {}
    for nom_jeu, chemin in CHEMINS.items():
        tous[nom_jeu] = analyser_jeu(chemin, generateur)
        afficher(nom_jeu, tous[nom_jeu])

    SORTIE.parent.mkdir(parents=True, exist_ok=True)
    with open(SORTIE, "w") as fichier:
        json.dump(tous, fichier, indent=2, ensure_ascii=False)
    print(f"\nRésultats enregistrés dans {SORTIE}")


if __name__ == "__main__":
    main()