"""Un terme age x sexe corrige-t-il le biais de la logistique par sexe et par age ?

calibration_sous_groupes.py montre que, dans NHANES III, la logistique rajeunit trop les
femmes de 20 a 59 ans (ecart de sexe -2,0 ans), alors que le MLP et le FT sont justes.
Hypothese : la logistique applique le meme effet du sexe a tous les ages, car elle ne
peut pas representer l'interaction age x sexe. On compare donc :
    - simple : logistique sur les 11 variables centrees-reduites ;
    - age_x_sexe : la meme, plus une seule variable age x sexe.
Les deux versions sont entrainees de la meme facon, sur bilans complets (comme
analyser_interactions_logistique.py) : seule la presence du terme change.

Protocole, fixe avant de lancer :
    - NHANES III, memes 5 folds (graine 42), meme grille de C que le reglage, C retenu au
      Brier moyen le plus bas pour chaque version ;
    - on garde le terme si les deux conditions sont remplies :
        1. Brier : la version age_x_sexe n'est pas moins bonne (ecart de Brier apparie
           plus petit que son erreur type, ou en sa faveur) ;
        2. calibration par sexe et age hors fold : le biais absolu moyen baisse, avec un
           intervalle bootstrap apparie a 95 % qui ne contient pas 0 ;
    - le test NHANES IV est evalue une seule fois, apres la decision, pour information.

    python -m scripts.analyse.fiabilite.tester_terme_age_sexe
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parents[3]))
from scripts.analyse.fiabilite.analyser_fiabilite import (
    CHEMIN_TEST, CHEMIN_TRAIN, GRAINE, calculer_metriques, charger,
)
from scripts.analyse.fiabilite.calibration_sous_groupes import (
    MIN_DECES, NB_BOOTSTRAP, biais_groupes, definir_groupes, resumer_biais,
)

GRILLE_C = (0.01, 0.1, 1.0, 10.0)
VERSIONS = ("simple", "age_x_sexe")
CHEMIN_SORTIE = Path("results/fiabilite/terme_age_sexe.json")


def preparer(X, version):
    """Variables d'entree de la version : les 11 colonnes, plus age x sexe si demande."""
    if version == "age_x_sexe":
        return np.column_stack([X, X[:, 0] * X[:, 1]])
    return X


def construire(C):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))


def hors_fold(X, y, version, C):
    """Probabilites hors fold, Brier par fold et coefficient du terme age x sexe."""
    kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=GRAINE)
    probas = np.zeros(len(y))
    briers, coefficients = [], []
    for idx_tr, idx_val in kfold.split(X, y):
        modele = construire(C).fit(preparer(X[idx_tr], version), y[idx_tr])
        probas[idx_val] = modele.predict_proba(preparer(X[idx_val], version))[:, 1]
        briers.append(float(np.mean((probas[idx_val] - y[idx_val]) ** 2)))
        if version == "age_x_sexe":
            coefficients.append(float(modele[-1].coef_[0][-1]))
    return probas, briers, coefficients


def calibration_sexe_age(age, femme, y, probas, generateur):
    """Biais par groupe sexe x age des deux versions, et ecart apparie (age_x_sexe - simple)."""
    groupes = definir_groupes(age, femme)
    groupes = {nom: g for nom, g in groupes.items() if y[g].sum() >= MIN_DECES}
    effectifs = {nom: len(g) for nom, g in groupes.items()}
    observe, _, biais = biais_groupes(y, probas, groupes)

    ecarts = np.zeros((NB_BOOTSTRAP, 2))
    for b in range(NB_BOOTSTRAP):
        indices = generateur.integers(0, len(y), size=len(y))
        _, _, biais_b = biais_groupes(y, probas, groupes, indices)
        r = {v: resumer_biais(biais_b[v], effectifs) for v in VERSIONS}
        ecarts[b] = [r["age_x_sexe"][cle] - r["simple"][cle] for cle in ("biais_absolu_moyen", "ecart_sexe")]

    return {
        "groupes": {g: {"taux_observe": float(observe[i]),
                        **{f"biais_{v}": float(biais[v][i]) for v in VERSIONS}}
                    for i, g in enumerate(groupes)},
        **{v: resumer_biais(biais[v], effectifs) for v in VERSIONS},
        "ecart_age_x_sexe_moins_simple": {
            cle: {"ic_bas": float(np.percentile(ecarts[:, j], 2.5)),
                  "ic_haut": float(np.percentile(ecarts[:, j], 97.5))}
            for j, cle in enumerate(("biais_absolu_moyen", "ecart_sexe"))},
    }


def afficher_calibration(titre, r):
    print(f"\n  {titre} : biais par groupe (age du risque predit - age du taux observe)")
    print(f"    {'groupe':12s} {'simple':>8s} {'age x sexe':>11s}")
    for g, valeurs in r["groupes"].items():
        print(f"    {g:12s} {valeurs['biais_simple']:+7.1f}  {valeurs['biais_age_x_sexe']:+9.1f}")
    for cle, nom in (("biais_absolu_moyen", "biais absolu moyen"), ("ecart_sexe", "ecart de sexe")):
        ic = r["ecart_age_x_sexe_moins_simple"][cle]
        reel = "*" if not (ic["ic_bas"] <= 0 <= ic["ic_haut"]) else " "
        print(f"    {nom:20s} {r['simple'][cle]:+6.1f} an -> {r['age_x_sexe'][cle]:+6.1f} an{reel}"
              f"  (ecart [{ic['ic_bas']:+.1f} ; {ic['ic_haut']:+.1f}])")


def main():
    X3, y3 = charger(CHEMIN_TRAIN)
    X4, y4 = charger(CHEMIN_TEST)
    generateur = np.random.default_rng(GRAINE)
    resultats = {"grille_C": list(GRILLE_C)}

    # 1. choix de C et Brier hors fold, pour chaque version
    probas3, briers, coefficients, C_retenu = {}, {}, {}, {}
    for version in VERSIONS:
        essais = {C: hors_fold(X3, y3, version, C) for C in GRILLE_C}
        C_retenu[version] = min(GRILLE_C, key=lambda C: np.mean(essais[C][1]))
        probas3[version], briers[version], coefficients[version] = essais[C_retenu[version]]
    gains = np.array(briers["simple"]) - np.array(briers["age_x_sexe"])   # > 0 : le terme aide
    erreur_type = gains.std(ddof=1) / np.sqrt(len(gains))
    condition_brier = gains.mean() > -erreur_type

    print("=== NHANES III, hors fold ===")
    for version in VERSIONS:
        m = calculer_metriques(y3, probas3[version])
        resultats[version] = {"C": C_retenu[version], "hors_fold": m, "brier_par_fold": briers[version]}
        print(f"  {version:11s} C={C_retenu[version]:<5} AUC {m['auc']:.4f}  Brier {m['brier']:.5f}  ECE {m['ece']:.4f}")
    print(f"  gain de Brier apparie : {gains.mean():+.5f} (erreur type {erreur_type:.5f}),"
          f" meilleur dans {int((gains > 0).sum())}/5 folds")
    print(f"  coefficient age x sexe par fold : " + ", ".join(f"{c:+.3f}" for c in coefficients["age_x_sexe"]))

    calibration3 = calibration_sexe_age(X3[:, 0], X3[:, 1].astype(int), y3, probas3, generateur)
    afficher_calibration("NHANES III hors fold", calibration3)
    ic = calibration3["ecart_age_x_sexe_moins_simple"]["biais_absolu_moyen"]
    condition_calibration = ic["ic_haut"] < 0
    garder = bool(condition_brier and condition_calibration)
    print(f"\n  Decision : Brier {'ok' if condition_brier else 'moins bon'},"
          f" calibration par sexe et age {'amelioree' if condition_calibration else 'pas amelioree'}"
          f" -> {'garder' if garder else 'ne pas garder'} le terme age x sexe")

    # 2. test NHANES IV, une seule fois, pour information
    probas4 = {v: construire(C_retenu[v]).fit(preparer(X3, v), y3).predict_proba(preparer(X4, v))[:, 1]
               for v in VERSIONS}
    print("\n=== Test NHANES IV (information) ===")
    for version in VERSIONS:
        m = calculer_metriques(y4, probas4[version])
        resultats[version]["test"] = m
        print(f"  {version:11s} AUC {m['auc']:.4f}  Brier {m['brier']:.5f}  ECE {m['ece']:.4f}")
    calibration4 = calibration_sexe_age(X4[:, 0], X4[:, 1].astype(int), y4, probas4, generateur)
    afficher_calibration("Test NHANES IV", calibration4)

    resultats.update({
        "gain_brier": {"moyen": float(gains.mean()), "erreur_type": float(erreur_type),
                       "folds_gagnes": int((gains > 0).sum())},
        "coefficient_age_x_sexe_par_fold": coefficients["age_x_sexe"],
        "calibration_sexe_age": {"nhanes3_hors_fold": calibration3, "nhanes4_test": calibration4},
        "decision": {"brier_ok": bool(condition_brier),
                     "calibration_amelioree": bool(condition_calibration), "garder_terme": garder},
    })
    with open(CHEMIN_SORTIE, "w") as fichier:
        json.dump(resultats, fichier, indent=2, ensure_ascii=False)
    print("\n  * = ecart reel entre les deux versions (bootstrap apparie, intervalle a 95 % sans 0)")
    print(f"Resultats dans {CHEMIN_SORTIE}")


if __name__ == "__main__":
    main()