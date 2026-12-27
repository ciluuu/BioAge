"""Bilans partiels : representation explicite des manquants ou imputation multiple ?

Deux approches, memes modeles, memes masques :
    - directe : le modele recoit le bilan partiel et son masque, puis le risque
      est converti en age ;
    - imputation : src/prediction/imputation.py complete le bilan avec les
      NB_VOISINS plus proches voisins, et on moyenne les ages obtenus.
Configurations : les 4 scenarios de analyser_scenarios.py et 1 a 7 biomarqueurs
masques au hasard (memes masques que analyser_folds_cv.py).

Criteres fixes avant de lancer :
    1. decalage d'age par rapport au bilan complet de la meme personne, en
       moyenne et par tranche d'age : il doit etre proche de 0 ;
    2. AUC et Brier du risque : ils ne doivent pas se degrader ;
    3. justesse de la marge (imputation) : l'age du bilan complet doit tomber
       dans age +- marge environ 2 fois sur 3.

Trois etudes, une seule commande (option --etude) :
    principale (quelques minutes) : logistique, MLP et FT, toutes les configurations.
        NHANES III hors fold (modeles de fold, donneurs = partie entrainement du
        fold), puis test NHANES IV une seule fois (modeles finaux, donneurs = tout
        NHANES III). Donne aussi l'ecart-type de (age biologique - age civil).
        Enregistre aussi le risque, l'age et la marge de chaque personne
        (predictions_imputation.npz), relus par comparer_options_application.py.
    tabpfn (plusieurs heures) : les 4 modeles sur un echantillon fixe de
        TAILLE_ECHANTILLON personnes par cohorte, 4 scenarios seulement. TabPFN
        demande 10 predictions par personne : l'etude complete prendrait des jours.
    donneurs (quelques minutes) : d'ou viennent les voisins ? Le test NHANES IV est
        coupe en deux moities au hasard. Les voisins sont pris soit dans NHANES III,
        soit dans la moitie A de NHANES IV (biomarqueurs seulement, sans les deces) ;
        l'evaluation se fait sur la moitie B. Les modeles ne changent pas. Mesure
        la part du decalage due a la population des voisins.

    python -m scripts.analyse.bilans_partiels.analyser_imputation                    # principale
    python -m scripts.analyse.bilans_partiels.analyser_imputation --etude donneurs
    systemd-inhibit python -m scripts.analyse.bilans_partiels.analyser_imputation --etude tabpfn
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).parents[3]))
from scripts.analyse.fiabilite.analyser_fiabilite import (
    CHEMIN_TEST, CHEMIN_TRAIN, GRAINE, MODELES, calculer_metriques, charger,
    charger_predicteurs_finaux, tirer_masques_fixes,
)
from scripts.analyse.fiabilite.analyser_folds_cv import NOMBRE_FOLDS, charger_predicteurs_fold
from scripts.analyse.bilans_partiels.analyser_scenarios import SCENARIOS, presents_scenario
from src.prediction.imputation import (
    NB_VOISINS, ages_depuis_risques, predire_age_impute, preparer_donneurs,
)

MODELES_RAPIDES = ("logistique", "mlp", "ft_transformer")
APPROCHES = ("directe", "imputation")
NIVEAUX_HASARD = range(1, 8)
TRANCHES_AGE = ((20, 40), (40, 60), (60, 91))
TAILLE_ECHANTILLON = 2000      # etude tabpfn
TAILLE_MORCEAU = 2000          # TabPFN predit par morceaux pour limiter la memoire
DOSSIER = Path("results/bilans_partiels")
SORTIES = {"principale": DOSSIER / "imputation.json",
           "tabpfn": DOSSIER / "imputation_tabpfn.json",
           "donneurs": DOSSIER / "imputation_donneurs.json"}
CHEMIN_PREDICTIONS = DOSSIER / "predictions_imputation.npz"


# ---------- Outils communs aux trois etudes ----------

def configurations(n_lignes, graine_hasard, avec_hasard=True):
    """Masques (n_lignes, 9) des 4 scenarios et, si demande, des niveaux au hasard."""
    masques = {scenario: presents_scenario(n_lignes, bio) for scenario, bio in SCENARIOS.items()}
    for k in (NIVEAUX_HASARD if avec_hasard else []):
        masques[f"hasard_{k}_manquants"] = tirer_masques_fixes(n_lignes, k, graine=graine_hasard(k))
    return masques


def predire(predicteurs, donneurs, X, masques, modeles):
    """Bilan complet, puis chaque configuration avec les deux approches."""
    complet = np.ones((len(X), 9), dtype=np.float32)
    sorties = {}
    for nom in modeles:
        risque = predicteurs[nom](X, complet)
        sorties[nom] = {"complet": {"risque": risque, "age": ages_depuis_risques(risque)}}
        for config, presents in masques.items():
            risque = predicteurs[nom](X, presents)
            sorties[nom][config] = {
                "directe": {"risque": risque, "age": ages_depuis_risques(risque)},
                "imputation": predire_age_impute(predicteurs[nom], X, presents, donneurs),
            }
    return sorties


def fusionner(morceaux):
    """Concatene des sorties de predire() obtenues sur plusieurs groupes de lignes."""
    if isinstance(morceaux[0], dict):
        return {cle: fusionner([m[cle] for m in morceaux]) for cle in morceaux[0]}
    return np.concatenate(morceaux)


def hors_fold_nhanes3(X, y, modeles, lignes=None, avec_hasard=True, predicteurs_en_plus=None):
    """Sorties hors fold sur NHANES III : modeles et donneurs du fold.

    lignes : indices a evaluer (toutes les personnes par defaut).
    predicteurs_en_plus : fonction num_fold -> dict de predicteurs a ajouter (TabPFN).
    Renvoie les sorties et les indices dans l'ordre des sorties.
    """
    lignes = np.arange(len(X)) if lignes is None else lignes
    morceaux, ordre = [], []
    kfold = StratifiedKFold(n_splits=NOMBRE_FOLDS, shuffle=True, random_state=GRAINE)
    for num_fold, (idx_tr, idx_val) in enumerate(kfold.split(X, y), start=1):
        idx = np.intersect1d(idx_val, lignes)
        predicteurs = charger_predicteurs_fold(num_fold)
        if predicteurs_en_plus is not None:
            predicteurs.update(predicteurs_en_plus(num_fold))
        masques = configurations(len(idx), lambda k: GRAINE + 100 * num_fold + k, avec_hasard)
        morceaux.append(predire(predicteurs, preparer_donneurs(X[idx_tr]), X[idx], masques, modeles))
        ordre.append(idx)
        print(f"  NHANES III | fold {num_fold}/{NOMBRE_FOLDS} : fait")
    return fusionner(morceaux), np.concatenate(ordre)


def resumer(y, age_civil, sorties):
    """Criteres de chaque modele, configuration et approche."""
    resultats = {}
    for nom in sorties:
        age_complet = sorties[nom]["complet"]["age"]
        resultats[nom] = {"complet": {**calculer_metriques(y, sorties[nom]["complet"]["risque"]),
                                      "ecart_type_age_bio_moins_civil": float(np.std(age_complet - age_civil))}}
        for config in sorties[nom]:
            if config == "complet":
                continue
            resultats[nom][config] = {}
            for approche in APPROCHES:
                s = sorties[nom][config][approche]
                ecart = s["age"] - age_complet
                r = calculer_metriques(y, s["risque"])
                r["decalage_moyen"] = float(ecart.mean())
                r["ecart_type_decalage"] = float(ecart.std())
                r["decalage_par_tranche"] = {
                    f"{bas}-{haut - 1}": float(ecart[(age_civil >= bas) & (age_civil < haut)].mean())
                    for bas, haut in TRANCHES_AGE}
                if approche == "imputation":
                    r["couverture_marge"] = float(np.mean(np.abs(ecart) <= s["marge"]))
                    r["marge_mediane"] = float(np.median(s["marge"]))
                resultats[nom][config][approche] = r
    return resultats


def aplatir(arbre, prefixe):
    """Transforme les sorties imbriquees de predire() en tableaux nommes.

    Exemple de nom : "nhanes4_test__logistique__nfs_seule__imputation__age".
    """
    if isinstance(arbre, dict):
        return {nom: tableau for cle, sous_arbre in arbre.items()
                for nom, tableau in aplatir(sous_arbre, f"{prefixe}__{cle}").items()}
    return {prefixe: np.asarray(arbre, dtype=np.float32)}


def enregistrer_predictions(cohortes):
    """Enregistre les predictions de chaque personne, pour les analyses qui les relisent.

    Parameters
    ----------
    cohortes : dict
        nom de cohorte -> (sorties de predire(), indices des personnes dans le CSV).
    """
    tableaux = {}
    for nom_cohorte, (sorties, indices) in cohortes.items():
        tableaux[f"{nom_cohorte}__indices"] = indices
        tableaux.update(aplatir(sorties, nom_cohorte))
    np.savez_compressed(CHEMIN_PREDICTIONS, **tableaux)
    print(f"\nPredictions par personne dans {CHEMIN_PREDICTIONS}")


def afficher(titre, resultats):
    print(f"\n=== {titre} ===")
    tranches = [f"{bas}-{haut - 1}" for bas, haut in TRANCHES_AGE]
    print(f"  {'modele':15s} {'configuration':22s} {'approche':10s} {'AUC':>6s} {'Brier':>6s}"
          f" {'decal.':>6s} " + " ".join(f"{t:>6s}" for t in tranches) + "  couverture  marge")
    for nom in resultats:
        for config, approches in resultats[nom].items():
            if config == "complet":
                continue
            for approche, r in approches.items():
                ligne = (f"  {nom:15s} {config:22s} {approche:10s} {r['auc']:6.3f} {r['brier']:6.4f}"
                         f" {r['decalage_moyen']:+6.1f} "
                         + " ".join(f"{r['decalage_par_tranche'][t]:+6.1f}" for t in tranches))
                if approche == "imputation":
                    ligne += f"  {r['couverture_marge']:9.0%}  {r['marge_mediane']:4.1f} an"
                print(ligne)
    print("\n  Bilan complet : ecart-type de (age biologique - age civil)")
    for nom in resultats:
        print(f"  {nom:15s} {resultats[nom]['complet']['ecart_type_age_bio_moins_civil']:5.1f} ans")


def par_morceaux(predire_lot):
    """Meme predicteur, applique par morceaux de TAILLE_MORCEAU lignes."""
    def predire_morceaux(X, presents):
        return np.concatenate([predire_lot(X[i:i + TAILLE_MORCEAU], presents[i:i + TAILLE_MORCEAU])
                               for i in range(0, len(X), TAILLE_MORCEAU)])
    return predire_morceaux


def tirer_echantillon(n_lignes, taille):
    """Indices fixes d'un echantillon (graine du projet)."""
    return np.sort(np.random.default_rng(GRAINE).choice(n_lignes, size=min(taille, n_lignes),
                                                         replace=False))


# ---------- Les trois etudes ----------

def etude_principale():
    X3, y3 = charger(CHEMIN_TRAIN)
    sorties3, idx = hors_fold_nhanes3(X3, y3, MODELES_RAPIDES)
    nhanes3 = resumer(y3[idx], X3[idx, 0], sorties3)
    afficher("NHANES III, hors fold", nhanes3)

    X4, y4 = charger(CHEMIN_TEST)
    sorties4 = predire(charger_predicteurs_finaux(sans=("tabpfn",)), preparer_donneurs(X3),
                       X4, configurations(len(X4), lambda k: GRAINE), MODELES_RAPIDES)
    test = resumer(y4, X4[:, 0], sorties4)
    afficher("Test NHANES IV", test)
    enregistrer_predictions({"nhanes3_hors_fold": (sorties3, idx),
                             "nhanes4_test": (sorties4, np.arange(len(X4)))})
    return {"nhanes3": nhanes3, "test": test}


def etude_tabpfn(taille):
    from scripts.analyse.coherence.analyser_coherence_folds import charger_tabpfn_fold   # importe TabPFN
    debut = time.time()
    X3, y3 = charger(CHEMIN_TRAIN)
    sorties3, idx = hors_fold_nhanes3(
        X3, y3, MODELES, lignes=tirer_echantillon(len(X3), taille), avec_hasard=False,
        predicteurs_en_plus=lambda f: {"tabpfn": par_morceaux(charger_tabpfn_fold(f))})
    nhanes3 = resumer(y3[idx], X3[idx, 0], sorties3)
    print(f"  NHANES III : {(time.time() - debut) / 60:.0f} min")

    X4, y4 = charger(CHEMIN_TEST)
    echantillon = tirer_echantillon(len(X4), taille)
    predicteurs = charger_predicteurs_finaux()
    predicteurs["tabpfn"] = par_morceaux(predicteurs["tabpfn"])
    X = X4[echantillon]
    sorties4 = predire(predicteurs, preparer_donneurs(X3), X,
                       configurations(len(X), None, avec_hasard=False), MODELES)
    test = resumer(y4[echantillon], X[:, 0], sorties4)
    print(f"  test : {(time.time() - debut) / 60:.0f} min")

    afficher(f"NHANES III, hors fold, echantillon de {taille}", nhanes3)
    afficher(f"Test NHANES IV, echantillon de {taille}", test)
    return {"taille_echantillon": taille, "nhanes3": nhanes3, "test": test}


def etude_donneurs():
    X3, _ = charger(CHEMIN_TRAIN)
    X4, y4 = charger(CHEMIN_TEST)
    ordre = np.random.default_rng(GRAINE).permutation(len(X4))
    moitie_a, moitie_b = ordre[:len(X4) // 2], ordre[len(X4) // 2:]
    predicteurs = charger_predicteurs_finaux(sans=("tabpfn",))
    masques = configurations(len(moitie_b), lambda k: GRAINE)

    resultats = {}
    for nom_base, X_donneurs in (("donneurs_nhanes3", X3), ("donneurs_nhanes4_moitie_a", X4[moitie_a])):
        sorties = predire(predicteurs, preparer_donneurs(X_donneurs), X4[moitie_b], masques,
                          MODELES_RAPIDES)
        resultats[nom_base] = resumer(y4[moitie_b], X4[moitie_b, 0], sorties)
        afficher(f"Test NHANES IV, moitie B, {nom_base}", resultats[nom_base])
    return resultats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--etude", choices=["principale", "tabpfn", "donneurs", "toutes"],
                        default="principale")
    parser.add_argument("--taille", type=int, default=TAILLE_ECHANTILLON, help="etude tabpfn")
    args = parser.parse_args()
    etudes = ["principale", "donneurs", "tabpfn"] if args.etude == "toutes" else [args.etude]

    for etude in etudes:
        print(f"\n##### Etude {etude} #####")
        if etude == "principale":
            resultats = etude_principale()
        elif etude == "tabpfn":
            resultats = etude_tabpfn(args.taille)
        else:
            resultats = etude_donneurs()
        with open(SORTIES[etude], "w") as fichier:
            json.dump({"nb_voisins": NB_VOISINS, "scenarios": SCENARIOS, **resultats}, fichier, indent=2)
        print(f"\nResultats dans {SORTIES[etude]}")


if __name__ == "__main__":
    main()