"""Coherence des ages predits par les 4 modeles, chez l'homme et chez la femme.

Trois verifications, faites de la meme facon pour les 4 modeles et les deux sexes :

- sensibilite au masquage : pour une meme personne, 20 masques avec k
  biomarqueurs absents (k de 0 a 7). On regarde l'age moyen et l'ecart-type
  de l'age predit. Les memes masques servent pour tous les modeles et les
  deux sexes ;
- profils de reference : un profil aux valeurs normales doit sortir plus jeune
  que son age civil, un profil ou tout est anormal doit sortir plus vieux ;
- effet de chaque biomarqueur : un seul biomarqueur passe d'une valeur normale
  a une valeur anormale (5 paliers), les autres restent normaux. L'age predit
  doit augmenter a chaque palier.

L'age biologique est sur une echelle commune aux deux sexes (conversion
PhenoAge) : a valeurs egales, l'ecart homme/femme reflete la difference de
mortalite entre les sexes.

Resultats dans results/fiabilite/coherence.json, sensibilite_masquage.png
et effet_biomarqueurs.png.
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.conversion.conversion import risque_vers_age_biologique
from src.ft_transformer.ft_transformer import charger_modele_ft
from src.mlp.mlp import charger_modele as charger_modele_mlp
from src.prediction.prediction_lot import (
    BIOMARQUEURS, moyennes_train_bio, predire_lot_ft,
    predire_lot_logistique, predire_lot_mlp, predire_lot_tabpfn,
)
from src.tabpfn.tabpfn import charger_modele_tabpfn

GRAINE = 42
CHEMIN_SORTIE = Path("results/fiabilite")
NB_BIOMARQUEURS = 9
NIVEAUX_MANQUANTS = list(range(0, 8))
NB_TIRAGES = 20
NB_PALIERS = 5
AGE_CIVIL = 50.0
SEXES = {"homme": 0, "femme": 1}
COULEURS = {"logistique": "#1f77b4", "mlp": "#ff7f0e",
            "ft_transformer": "#2ca02c", "tabpfn": "#d62728"}

# Valeurs dans les normes usuelles
VALEURS_NORMALES = {
    "albumine_g_L": 45.0, "creatinine_umol_L": 80.0, "glucose_mmol_L": 5.0,
    "crp_mg_L": 1.0, "lymphocytes_pct": 30.0, "vgm_fL": 90.0,
    "idr_pct": 13.0, "pal_U_L": 70.0, "leucocytes_1000_uL": 6.0,
}

# Valeurs hors normes : albumine et lymphocytes vers le bas, les autres vers le haut
VALEURS_ANORMALES = {
    "albumine_g_L": 32.0, "creatinine_umol_L": 130.0, "glucose_mmol_L": 8.5,
    "crp_mg_L": 20.0, "lymphocytes_pct": 15.0, "vgm_fL": 105.0,
    "idr_pct": 17.0, "pal_U_L": 160.0, "leucocytes_1000_uL": 12.0,
}


def construire_vecteur(est_femme, valeurs):
    """Vecteur (11,) dans l'ordre du projet : age, sexe, 9 biomarqueurs (CRP en log1p)."""
    vecteur = [AGE_CIVIL, est_femme]
    for bio in BIOMARQUEURS:
        valeur = valeurs[bio]
        if bio == "crp_mg_L":
            valeur = np.log1p(valeur)
        vecteur.append(valeur)
    return np.array(vecteur, dtype=np.float32)


def risques_vers_ages(risques):
    """Convertit un tableau de risques en ages biologiques."""
    return np.array([risque_vers_age_biologique(float(r)) for r in risques])


def tirer_presents(n_manquants, rng):
    """NB_TIRAGES masques (NB_TIRAGES, 9) avec exactement n_manquants absents."""
    presents = np.ones((NB_TIRAGES, NB_BIOMARQUEURS), dtype=np.float32)
    if n_manquants > 0:
        for i in range(NB_TIRAGES):
            idx = rng.choice(NB_BIOMARQUEURS, size=n_manquants, replace=False)
            presents[i, idx] = 0.0
    return presents


def mesurer_sensibilite(predicteurs, est_femme, presents):
    """Age moyen et ecart-type de l'age predit selon les biomarqueurs retires.

    Parameters
    ----------
    predicteurs : dict
        nom du modele -> fonction (X, presents) -> probas.
    est_femme : int
        0 = homme, 1 = femme.
    presents : ndarray (len(NIVEAUX_MANQUANTS) * NB_TIRAGES, 9)
        Les masques, tires une seule fois pour tout le script.

    Returns
    -------
    dict
        Par modele : age moyen et ecart-type pour chaque niveau de masquage.
    """
    X = np.tile(construire_vecteur(est_femme, VALEURS_NORMALES), (len(presents), 1))
    resultats = {}
    for nom, predire_lot in predicteurs.items():
        ages = risques_vers_ages(predire_lot(X, presents))
        ages = ages.reshape(len(NIVEAUX_MANQUANTS), NB_TIRAGES)
        resultats[nom] = {"age_moyen": ages.mean(axis=1).tolist(),
                          "ecart_type": ages.std(axis=1).tolist()}
        print(f"  {nom:15s} | age : {ages.mean(axis=1)[0]:5.1f} (complet) -> "
              f"{ages.mean(axis=1)[-1]:5.1f} (7 manquants) | "
              f"ecart-type max {ages.std(axis=1).max():.1f} an")
    return resultats


def tester_profils(predicteurs, est_femme):
    """Profil normal et profil anormal, tous les biomarqueurs renseignes.

    Returns
    -------
    dict
        Par modele : ages predits et resultat (bool) des deux tests.
    """
    X = np.stack([construire_vecteur(est_femme, VALEURS_NORMALES),
                  construire_vecteur(est_femme, VALEURS_ANORMALES)])
    presents = np.ones((len(X), NB_BIOMARQUEURS), dtype=np.float32)
    resultats = {}
    for nom, predire_lot in predicteurs.items():
        age_normal, age_anormal = risques_vers_ages(predire_lot(X, presents))
        normal_ok = bool(age_normal < AGE_CIVIL)
        anormal_ok = bool(age_anormal > AGE_CIVIL)
        print(f"  {nom:15s} | normal {age_normal:5.1f} [{'OK' if normal_ok else 'ECHEC'}] | "
              f"anormal {age_anormal:5.1f} [{'OK' if anormal_ok else 'ECHEC'}]")
        resultats[nom] = {
            "age_profil_normal": float(age_normal),
            "age_profil_anormal": float(age_anormal),
            "normal_plus_jeune": normal_ok,
            "anormal_plus_vieux": anormal_ok,
        }
    return resultats


def mesurer_effet_biomarqueurs(predicteurs, est_femme):
    """Effet de chaque biomarqueur pris seul, de normal a anormal en NB_PALIERS.

    Returns
    -------
    dict
        Par modele et par biomarqueur : ages aux paliers, effet en annees
        (dernier palier - premier) et si l'age augmente a chaque palier.
    """
    lignes = []
    for bio in BIOMARQUEURS:
        paliers = np.linspace(VALEURS_NORMALES[bio], VALEURS_ANORMALES[bio], NB_PALIERS)
        for valeur in paliers:
            lignes.append(construire_vecteur(est_femme, {**VALEURS_NORMALES, bio: valeur}))
    X = np.stack(lignes)
    presents = np.ones((len(X), NB_BIOMARQUEURS), dtype=np.float32)

    resultats = {}
    for nom, predire_lot in predicteurs.items():
        ages = risques_vers_ages(predire_lot(X, presents)).reshape(NB_BIOMARQUEURS, NB_PALIERS)
        resultats[nom] = {}
        for j, bio in enumerate(BIOMARQUEURS):
            resultats[nom][bio] = {
                "ages": ages[j].tolist(),
                "effet": float(ages[j, -1] - ages[j, 0]),
                "croissant": bool(np.all(np.diff(ages[j]) >= 0)),
            }
        nb_croissants = sum(r["croissant"] for r in resultats[nom].values())
        print(f"  {nom:15s} | age croissant pour {nb_croissants}/9 biomarqueurs")
    return resultats


def tracer_sensibilite(resultats):
    """Ecart-type de l'age predit selon le nombre de biomarqueurs, un panneau par sexe."""
    biomarqueurs_dispo = [NB_BIOMARQUEURS - k for k in NIVEAUX_MANQUANTS]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, (sexe, par_modele) in zip(axes, resultats.items()):
        for nom, valeurs in par_modele.items():
            ax.plot(biomarqueurs_dispo, valeurs["ecart_type"], marker="o",
                    label=nom, color=COULEURS[nom], linewidth=2)
        ax.set_title(sexe.capitalize())
        ax.set_xlabel("Nombre de biomarqueurs disponibles")
        ax.invert_xaxis()
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Ecart-type de l'age predit (annees)")
    axes[0].legend()
    fig.suptitle(f"Sensibilite au choix des biomarqueurs manquants ({NB_TIRAGES} masques)")
    fig.tight_layout()
    fig.savefig(CHEMIN_SORTIE / "sensibilite_masquage.png", dpi=120)
    plt.close(fig)


def tracer_effets(resultats):
    """Effet en annees de chaque biomarqueur, par modele, un panneau par sexe."""
    positions = np.arange(NB_BIOMARQUEURS)
    largeur = 0.2
    fig, axes = plt.subplots(2, 1, figsize=(13, 9), sharey=True)
    for ax, (sexe, par_modele) in zip(axes, resultats.items()):
        for i, (nom, par_bio) in enumerate(par_modele.items()):
            effets = [par_bio[bio]["effet"] for bio in BIOMARQUEURS]
            ax.bar(positions + (i - 1.5) * largeur, effets, width=largeur,
                   label=nom, color=COULEURS[nom])
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xticks(positions)
        ax.set_xticklabels(BIOMARQUEURS, rotation=20, ha="right")
        ax.set_title(sexe.capitalize())
        ax.set_ylabel("Effet sur l'age predit (annees)")
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend()
    fig.suptitle("Effet de chaque biomarqueur pris seul (valeur normale -> anormale)")
    fig.tight_layout()
    fig.savefig(CHEMIN_SORTIE / "effet_biomarqueurs.png", dpi=120)
    plt.close(fig)


def main():
    CHEMIN_SORTIE.mkdir(parents=True, exist_ok=True)

    print("Chargement des 4 modeles...")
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

    # Masques tires une seule fois : identiques pour les 4 modeles et les deux sexes
    rng = np.random.default_rng(GRAINE)
    presents = np.concatenate([tirer_presents(k, rng) for k in NIVEAUX_MANQUANTS])

    resultats = {"sensibilite_masquage": {}, "profils": {}, "effet_biomarqueurs": {}}
    for sexe, est_femme in SEXES.items():
        print(f"\n===== {sexe} de {AGE_CIVIL:.0f} ans =====")
        print("Sensibilite au masquage")
        resultats["sensibilite_masquage"][sexe] = mesurer_sensibilite(predicteurs, est_femme, presents)
        print("Profils de reference")
        resultats["profils"][sexe] = tester_profils(predicteurs, est_femme)
        print("Effet de chaque biomarqueur")
        resultats["effet_biomarqueurs"][sexe] = mesurer_effet_biomarqueurs(predicteurs, est_femme)

    with open(CHEMIN_SORTIE / "coherence.json", "w") as fichier:
        json.dump(resultats, fichier, indent=2)
    tracer_sensibilite(resultats["sensibilite_masquage"])
    tracer_effets(resultats["effet_biomarqueurs"])
    print(f"\nResultats dans {CHEMIN_SORTIE}/ (coherence.json, sensibilite_masquage.png, effet_biomarqueurs.png)")


if __name__ == "__main__":
    main()