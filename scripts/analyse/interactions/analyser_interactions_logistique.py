"""Les donnees contiennent-elles des interactions utiles pour predire la mortalite ?

Une interaction : l'effet d'un biomarqueur sur le risque depend de la valeur d'un autre.
Une regression logistique simple ne peut pas en representer : chaque variable ajoute son
effet au log-odds, quelle que soit la valeur des autres. On compare donc :
    - simple : logistique sur les 11 variables (age, sexe, 9 biomarqueurs) centrees-reduites ;
    - interactions : la meme, plus les 55 produits deux a deux (36 paires de biomarqueurs,
      age x biomarqueur, sexe x biomarqueur, age x sexe).
Bilans complets : la question porte sur les donnees, pas sur les manquants.

Protocole, fixe avant de lancer :
    - NHANES III, memes 5 folds que le reste du projet (graine 42) ;
    - meme grille de regularisation que le reglage, C dans {0,01 ; 0,1 ; 1 ; 10}, C retenu
      au Brier moyen le plus bas, pour chaque version ;
    - regle de decision du reglage : si l'ecart de Brier apparie entre les deux versions est
      plus petit que son erreur type (ecart-type / racine de 5), elles sont equivalentes et
      on garde la plus simple : pas d'interaction utile ;
    - une interaction est stable si son coefficient a le meme signe dans les 5 folds et
      vaut au moins 0,1 en valeur absolue (log-odds par ecart-type x ecart-type).
Le test NHANES IV est evalue une seule fois, apres la decision, pour information.
"""
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

sys.path.insert(0, str(Path(__file__).parents[3]))
from scripts.analyse.fiabilite.analyser_fiabilite import (
    CHEMIN_TEST, CHEMIN_TRAIN, GRAINE, calculer_metriques, charger,
)

GRILLE_C = (0.01, 0.1, 1.0, 10.0)
SEUIL_COEFFICIENT = 0.1
VARIABLES = ["age", "sexe", "albumine", "creatinine", "glucose", "crp", "lymphocytes",
             "vgm", "idr", "pal", "leucocytes"]
TERMES_CROISES = [f"{a} x {b}" for a, b in combinations(VARIABLES, 2)]
CHEMIN_SORTIE = Path("results/interactions/logistique_interactions.json")


def construire(version, C):
    """Pipeline de la version demandee."""
    etapes = [StandardScaler()]
    if version == "interactions":
        etapes.append(PolynomialFeatures(degree=2, interaction_only=True, include_bias=False))
    etapes.append(LogisticRegression(C=C, max_iter=5000))
    return make_pipeline(*etapes)


def cv(X, y, version, C):
    """Metriques par fold, et coefficients des termes croises (version interactions)."""
    kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=GRAINE)
    metriques, coefficients = [], []
    for idx_tr, idx_val in kfold.split(X, y):
        modele = construire(version, C).fit(X[idx_tr], y[idx_tr])
        metriques.append(calculer_metriques(y[idx_val], modele.predict_proba(X[idx_val])[:, 1]))
        if version == "interactions":
            coefficients.append(modele[-1].coef_[0][len(VARIABLES):])
    return metriques, np.array(coefficients)


def main():
    X, y = charger(CHEMIN_TRAIN)
    resultats = {"grille_C": list(GRILLE_C)}
    meilleurs = {}
    for version in ("simple", "interactions"):
        par_C = {}
        for C in GRILLE_C:
            metriques, coefficients = cv(X, y, version, C)
            par_C[C] = {"brier_par_fold": [m["brier"] for m in metriques],
                        "brier": float(np.mean([m["brier"] for m in metriques])),
                        "auc": float(np.mean([m["auc"] for m in metriques])),
                        "ece": float(np.mean([m["ece"] for m in metriques])),
                        "coefficients": coefficients}
            print(f"  {version:12s} C={C:<5} Brier {par_C[C]['brier']:.5f}  AUC {par_C[C]['auc']:.4f}"
                  f"  ECE {par_C[C]['ece']:.4f}")
        C_retenu = min(par_C, key=lambda c: par_C[c]["brier"])
        meilleurs[version] = (C_retenu, par_C[C_retenu])
        resultats[version] = {"C_retenu": C_retenu,
                              "par_C": {str(c): {k: v for k, v in r.items() if k != "coefficients"}
                                        for c, r in par_C.items()}}

    # Decision : comparaison appariee fold par fold
    brier_simple = np.array(meilleurs["simple"][1]["brier_par_fold"])
    brier_inter = np.array(meilleurs["interactions"][1]["brier_par_fold"])
    gain = brier_simple - brier_inter                       # > 0 : les interactions aident
    erreur_type = float(gain.std(ddof=1) / np.sqrt(len(gain)))
    utile = bool(gain.mean() > erreur_type)
    resultats["decision"] = {"gain_brier_moyen": float(gain.mean()), "erreur_type": erreur_type,
                             "folds_ou_les_interactions_aident": int((gain > 0).sum()),
                             "interactions_utiles": utile}

    # Termes croises stables
    coefficients = meilleurs["interactions"][1]["coefficients"]       # (5 folds, 55 termes)
    termes = []
    for k, nom in enumerate(TERMES_CROISES):
        valeurs = coefficients[:, k]
        stable = bool((np.all(valeurs > 0) or np.all(valeurs < 0))
                      and abs(valeurs.mean()) >= SEUIL_COEFFICIENT)
        termes.append({"terme": nom, "moyenne": float(valeurs.mean()), "min": float(valeurs.min()),
                       "max": float(valeurs.max()), "stable": stable})
    termes.sort(key=lambda t: -abs(t["moyenne"]))
    resultats["termes_croises"] = termes

    # Test NHANES IV, une seule fois, pour information
    X4, y4 = charger(CHEMIN_TEST)
    resultats["test_nhanes4"] = {}
    for version, (C, _) in meilleurs.items():
        modele = construire(version, C).fit(X, y)
        resultats["test_nhanes4"][version] = calculer_metriques(y4, modele.predict_proba(X4)[:, 1])

    print(f"\nC retenu : simple {meilleurs['simple'][0]}, interactions {meilleurs['interactions'][0]}")
    d = resultats["decision"]
    print(f"Gain de Brier des interactions : {d['gain_brier_moyen']:+.5f} (erreur type {d['erreur_type']:.5f}),"
          f" meilleur dans {d['folds_ou_les_interactions_aident']} folds sur 5")
    if utile:
        print("=> interactions utiles")
    elif gain.mean() < -erreur_type:
        print("=> les interactions degradent le Brier : on garde la version simple")
    else:
        print("=> pas de gain mesurable : versions equivalentes, on garde la version simple")
    print("\nTermes croises les plus forts (log-odds par ecart-type x ecart-type) :")
    for t in termes[:12]:
        print(f"  {t['terme']:28s} {t['moyenne']:+.3f}  [{t['min']:+.3f} ; {t['max']:+.3f}]"
              f"  {'stable' if t['stable'] else ''}")
    print("\nTest NHANES IV (information) :")
    for version, m in resultats["test_nhanes4"].items():
        print(f"  {version:12s} AUC {m['auc']:.4f}  Brier {m['brier']:.4f}  ECE {m['ece']:.4f}")

    CHEMIN_SORTIE.parent.mkdir(parents=True, exist_ok=True)
    with open(CHEMIN_SORTIE, "w") as fichier:
        json.dump(resultats, fichier, indent=2)
    print(f"\nResultats dans {CHEMIN_SORTIE}")


if __name__ == "__main__":
    main()