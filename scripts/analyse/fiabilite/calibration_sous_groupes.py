"""Calibration par sous-groupe : sexe x tranche d'age, avec un bilan complet et avec 2 biomarqueurs.

Dans chaque groupe, on compare le risque moyen predit par chaque modele au taux de deces
observe. Les deux sont convertis en age avec la formule de PhenoAge : la difference est
le biais du modele dans ce groupe, en annees.

Ce test remplace la comparaison avec l'ecart femme - homme brut (ecart_sexe_observe.py).
Cet ecart brut mesure l'effet total du sexe, alors qu'un modele inverse le sexe a
biomarqueurs fixes : une partie de l'ecart peut deja passer par les biomarqueurs.
Ici la reference est le nombre de deces reellement observes chez les femmes et chez les
hommes de chaque tranche. Un modele qui sous-estime l'effet du sexe predit trop de deces
chez les femmes et pas assez chez les hommes.

Aucun modele n'est relance. Les probabilites viennent de :
    - results/fiabilite/folds_cv.npz : NHANES III hors fold (analyser_folds_cv.py) ;
    - results/fiabilite/probas_vs_manquants.npz : NHANES IV (analyser_fiabilite.py).
Avec 2 biomarqueurs (7 manquants), le risque de chaque personne est la moyenne sur les
tirages de masques.

Bootstrap apparie (memes personnes pour les 4 modeles) : intervalle a 95 % du biais de
chaque groupe, et de l'ecart de biais moyen entre chaque modele et la logistique.

    python -m scripts.analyse.fiabilite.calibration_sous_groupes
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[3]))
from scripts.analyse.fiabilite.analyser_fiabilite import CHEMIN_TEST, CHEMIN_TRAIN, MODELES, charger
from src.prediction.imputation import ages_depuis_risques

DOSSIER = Path("results/fiabilite")
CHEMIN_SORTIE = DOSSIER / "calibration_sous_groupes.json"
REFERENCE = "logistique"
TRANCHES_AGE = ((20, 40), (40, 60), (60, 91))
SEXES = {"homme": 0, "femme": 1}
NIVEAUX = {"9_biomarqueurs": 0, "2_biomarqueurs": 7}   # indice = nombre de manquants
NB_BOOTSTRAP = 2000
MIN_DECES = 10   # en dessous, le taux observe est trop instable
GRAINE = 42


def charger_cohortes():
    """Age, sexe, deces et risques predits de chaque cohorte.

    Returns
    -------
    dict
        nom de cohorte -> {"age", "femme", "y", "risques": {niveau: {modele: (n,)}}}.
    """
    X3, y3 = charger(CHEMIN_TRAIN)
    hors_fold = np.load(DOSSIER / "folds_cv.npz")
    X4, y4 = charger(CHEMIN_TEST)
    test = np.load(DOSSIER / "probas_vs_manquants.npz")
    if not np.array_equal(test["y"], y4):
        raise ValueError("probas_vs_manquants.npz ne correspond pas a test.csv")

    cohortes = {
        "nhanes3_hors_fold": {
            "age": X3[:, 0], "femme": X3[:, 1].astype(int), "y": y3,
            "risques": {nom_niveau: {nom: hors_fold[f"probas_oof_{nom}"][k] for nom in MODELES}
                        for nom_niveau, k in NIVEAUX.items()}},
        "nhanes4_test": {
            "age": X4[:, 0], "femme": X4[:, 1].astype(int), "y": y4,
            # moyenne sur les tirages de masques (identiques a 0 manquant)
            "risques": {nom_niveau: {nom: test[f"probas_{nom}"][k].mean(axis=0) for nom in MODELES}
                        for nom_niveau, k in NIVEAUX.items()}},
    }
    return cohortes


def definir_groupes(age, femme):
    """Indices de chaque groupe sexe x tranche d'age.

    Returns
    -------
    dict
        nom du groupe (par exemple "femme 40-59") -> indices des personnes.
    """
    groupes = {}
    for nom_sexe, valeur in SEXES.items():
        for bas, haut in TRANCHES_AGE:
            dedans = (femme == valeur) & (age >= bas) & (age < haut)
            groupes[f"{nom_sexe} {bas}-{haut - 1}"] = np.where(dedans)[0]
    return groupes


def biais_groupes(y, risques, groupes, indices=None):
    """Biais de chaque modele dans chaque groupe, en annees.

    Biais = age du risque moyen predit - age du taux de deces observe. Positif : le
    modele vieillit le groupe (il predit trop de deces).

    Parameters
    ----------
    y : np.ndarray (n,)
    risques : dict
        modele -> risques predits (n,).
    groupes : dict
        nom du groupe -> indices dans la cohorte.
    indices : np.ndarray, optional
        Tirage bootstrap (indices avec remise). Par defaut, toutes les personnes.

    Returns
    -------
    observe : np.ndarray (nb groupes,)
        Taux de deces observe.
    predit : dict
        modele -> risque moyen predit (nb groupes,).
    biais : dict
        modele -> biais en annees (nb groupes,).
    """
    if indices is None:
        poids = np.ones(len(y))
    else:
        poids = np.bincount(indices, minlength=len(y)).astype(float)   # nb de fois tiree
    observe = np.array([np.average(y[g], weights=poids[g]) for g in groupes.values()])
    age_observe = ages_depuis_risques(observe)
    predit, biais = {}, {}
    for nom, r in risques.items():
        predit[nom] = np.array([np.average(r[g], weights=poids[g]) for g in groupes.values()])
        biais[nom] = ages_depuis_risques(predit[nom]) - age_observe
    return observe, predit, biais


def resumer_biais(biais, effectifs):
    """Biais absolu moyen (pondere par l'effectif) et ecart de sexe du modele.

    L'ecart de sexe est la moyenne, sur les tranches, de (biais chez les femmes - biais
    chez les hommes). Proche de 0 : le modele traite le sexe comme les donnees.
    Positif : il vieillit les femmes par rapport aux hommes (effet du sexe trop faible).
    """
    noms = list(effectifs)
    femmes = np.array([n.startswith("femme") for n in noms])
    return {"biais_absolu_moyen": float(np.average(np.abs(biais), weights=list(effectifs.values()))),
            "ecart_sexe": float(np.mean(biais[femmes] - biais[~femmes]))}


def analyser(cohorte, generateur):
    """Biais par groupe et bootstrap apparie pour une cohorte et un niveau de masquage."""
    y = cohorte["y"]
    groupes = definir_groupes(cohorte["age"], cohorte["femme"])
    trop_petits = [nom for nom, g in groupes.items() if y[g].sum() < MIN_DECES]
    for nom in trop_petits:
        del groupes[nom]
    effectifs = {nom: len(g) for nom, g in groupes.items()}

    resultats = {"groupes_ignores": trop_petits, "niveaux": {}}
    for nom_niveau, risques in cohorte["risques"].items():
        observe, predit, biais = biais_groupes(y, risques, groupes)

        # bootstrap apparie : memes personnes pour tous les modeles
        tirages_biais = {nom: np.zeros((NB_BOOTSTRAP, len(groupes))) for nom in MODELES}
        tirages_resume = {nom: np.zeros((NB_BOOTSTRAP, 2)) for nom in MODELES}
        for b in range(NB_BOOTSTRAP):
            indices = generateur.integers(0, len(y), size=len(y))
            _, _, biais_b = biais_groupes(y, risques, groupes, indices)
            for nom in MODELES:
                tirages_biais[nom][b] = biais_b[nom]
                r = resumer_biais(biais_b[nom], effectifs)
                tirages_resume[nom][b] = (r["biais_absolu_moyen"], r["ecart_sexe"])

        par_modele = {}
        for nom in MODELES:
            ic = np.percentile(tirages_biais[nom], [2.5, 97.5], axis=0)
            par_modele[nom] = {
                "groupes": {g: {"risque_predit": float(predit[nom][i]), "biais_ans": float(biais[nom][i]),
                                "ic_bas": float(ic[0, i]), "ic_haut": float(ic[1, i])}
                            for i, g in enumerate(groupes)},
                **resumer_biais(biais[nom], effectifs),
            }
            if nom != REFERENCE:
                ecarts = tirages_resume[nom] - tirages_resume[REFERENCE]
                par_modele[nom]["ecart_a_la_reference"] = {
                    cle: {"ic_bas": float(np.percentile(ecarts[:, j], 2.5)),
                          "ic_haut": float(np.percentile(ecarts[:, j], 97.5))}
                    for j, cle in enumerate(("biais_absolu_moyen", "ecart_sexe"))}
        resultats["niveaux"][nom_niveau] = {
            "observe": {g: {"n": effectifs[g], "deces": int(y[groupes[g]].sum()),
                            "taux": float(observe[i])} for i, g in enumerate(groupes)},
            "modeles": par_modele,
        }
    return resultats


def afficher(nom_cohorte, resultats):
    for nom_niveau, r in resultats["niveaux"].items():
        print(f"\n=== {nom_cohorte}, {nom_niveau.replace('_', ' ')} ===")
        groupes = list(r["observe"])
        print(f"  {'groupe':12s} {'n':>6s} {'deces':>6s} {'observe':>8s}  "
              + "  ".join(f"{nom[:14]:>14s}" for nom in MODELES))
        for g in groupes:
            o = r["observe"][g]
            cellules = [f"{r['modeles'][nom]['groupes'][g]['biais_ans']:+5.1f} an"
                        f"{'*' if not (r['modeles'][nom]['groupes'][g]['ic_bas'] <= 0 <= r['modeles'][nom]['groupes'][g]['ic_haut']) else ' '}"
                        for nom in MODELES]
            print(f"  {g:12s} {o['n']:6d} {o['deces']:6d} {o['taux']:8.1%}  "
                  + "  ".join(f"{c:>14s}" for c in cellules))
        for cle, titre in (("biais_absolu_moyen", "biais absolu moyen"), ("ecart_sexe", "ecart de sexe")):
            cellules = []
            for nom in MODELES:
                m = r["modeles"][nom]
                texte = f"{m[cle]:+.1f}" if cle == "ecart_sexe" else f"{m[cle]:.1f}"
                if nom == REFERENCE:
                    texte += " "
                else:
                    ic = m["ecart_a_la_reference"][cle]
                    texte += "*" if not (ic["ic_bas"] <= 0 <= ic["ic_haut"]) else " "
                cellules.append(texte + " an")
            print(f"  {titre:35s}  " + "  ".join(f"{c:>14s}" for c in cellules))
    if resultats["groupes_ignores"]:
        print(f"  groupes ignores (moins de {MIN_DECES} deces) : {', '.join(resultats['groupes_ignores'])}")


def main():
    generateur = np.random.default_rng(GRAINE)
    tous = {"reference": REFERENCE, "nb_bootstrap": NB_BOOTSTRAP}
    for nom_cohorte, cohorte in charger_cohortes().items():
        tous[nom_cohorte] = analyser(cohorte, generateur)
        afficher(nom_cohorte, tous[nom_cohorte])
    with open(CHEMIN_SORTIE, "w") as fichier:
        json.dump(tous, fichier, indent=2, ensure_ascii=False)
    print("\nLecture : biais = age du risque predit - age du taux observe (positif = le modele vieillit le groupe).")
    print("  * sur un groupe : intervalle a 95 % sans 0, le biais est reel.")
    print(f"  * sur un resume : ecart reel avec la {REFERENCE} (bootstrap apparie).")
    print(f"Resultats dans {CHEMIN_SORTIE}")


if __name__ == "__main__":
    main()