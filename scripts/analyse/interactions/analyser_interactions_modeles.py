"""Quelles interactions chaque modele a-t-il apprises ? Profils croises sur les 5 folds.

Pour une paire de variables (i, j) et une personne reelle de NHANES III, on fabrique
4 versions de son bilan, ses autres valeurs restant inchangees :
    (m, m)  i et j a une valeur mediane     (a, m)  i anormal, j median
    (m, a)  i median, j anormal             (a, a)  i et j anormaux
Double difference (DD) du log-odds du risque :
    DD = logit(a, a) - logit(a, m) - logit(m, a) + logit(m, m)
Sans interaction, l'effet de i ne depend pas de j et DD = 0. DD > 0 : les deux anomalies
ensemble sont plus graves que la somme de leurs effets separes.

Choix fixes avant de lancer :
    - valeur mediane : 50e percentile de NHANES III ; valeur anormale du cote du risque :
      90e percentile, ou 10e pour l'albumine et les lymphocytes (plus bas = plus de risque) ;
      age : 50e et 90e percentiles ; sexe : homme (m) et femme (a) ;
    - 54 paires : les 36 paires de biomarqueurs, age x biomarqueur et sexe x biomarqueur ;
    - personnes : NB_PERSONNES tirees au hasard (graine 42) dans la partie validation de
      chaque fold, predites par le modele de ce fold (hors fold) ; bilans complets ;
    - modeles : logistique, MLP, FT et, avec --avec-tabpfn, TabPFN, plus la reference
      « donnees » : la logistique avec termes croises (C lu dans
      results/interactions/logistique_interactions.json), qui mesure ce que les donnees
      contiennent sur la meme echelle ;
    - interaction apprise et stable : meme signe dans les 5 folds et |DD moyenne| >= 0,1.
La logistique simple donne DD = 0 par construction : c'est un controle du calcul.
Les personnes tirees sont les memes avec ou sans TabPFN (a nombre egal) : les resultats
des autres modeles sont identiques d'une execution a l'autre. TabPFN demande
54 x 4 x NB_PERSONNES x 5 predictions (environ 10 h pour 200 personnes par fold) ;
--personnes reduit ce nombre, pour tous les modeles a la fois (comparaison appariee).

    python -m scripts.analyse.interactions.analyser_interactions_modeles                 # minutes
    systemd-inhibit python -m scripts.analyse.interactions.analyser_interactions_modeles --avec-tabpfn
    python -m scripts.analyse.interactions.analyser_interactions_modeles --percentile 75   # sensibilite
La verification de sensibilite (valeur anormale au 75e percentile, 25e pour l'albumine et les
lymphocytes) doit garder les memes conclusions ; ses resultats vont dans un fichier a part.
"""
import argparse
import json
import sys
import time
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).parents[3]))
from scripts.analyse.fiabilite.analyser_fiabilite import CHEMIN_TRAIN, GRAINE, charger
from scripts.analyse.fiabilite.analyser_folds_cv import NOMBRE_FOLDS, charger_predicteurs_fold
from scripts.analyse.interactions.analyser_interactions_logistique import (
    CHEMIN_SORTIE as CHEMIN_LOGISTIQUE, VARIABLES, construire,
)

NB_PERSONNES = 200                 # par fold
SEUIL_DD = 0.1
CHEMIN_SORTIE = Path("results/interactions/interactions_modeles.json")
COLONNES_BAS_RISQUE = {2, 6}       # albumine, lymphocytes : plus bas = plus de risque
PAIRES = [(i, j) for i, j in combinations(range(len(VARIABLES)), 2) if (i, j) != (0, 1)]
NOMS_PAIRES = [f"{VARIABLES[i]} x {VARIABLES[j]}" for i, j in PAIRES]
COULEURS = {"donnees": "#444444", "logistique": "#257de0", "mlp": "#f47230",
            "ft_transformer": "#00b894", "tabpfn": "#f2a600"}
NOMS = {"donnees": "Données (logistique + termes croisés)", "logistique": "Logistique",
        "mlp": "MLP", "ft_transformer": "FT-Transformer", "tabpfn": "TabPFN"}


def valeurs_de_reference(X, percentile=90):
    """Valeur mediane et valeur anormale (cote risque) de chaque colonne."""
    mediane = np.percentile(X, 50, axis=0)
    anormale = np.percentile(X, percentile, axis=0)
    for c in COLONNES_BAS_RISQUE:
        anormale[c] = np.percentile(X[:, c], 100 - percentile)
    mediane[1], anormale[1] = 0.0, 1.0                     # sexe : homme / femme
    return mediane, anormale


def profils(X, mediane, anormale):
    """Les 4 versions de chaque personne pour chaque paire : (paires, 4, n, 11)."""
    sortie = np.repeat(X[None, None], len(PAIRES), axis=0).repeat(4, axis=1).astype(np.float32)
    for k, (i, j) in enumerate(PAIRES):
        for v, (vi, vj) in enumerate([(mediane, mediane), (anormale, mediane),
                                      (mediane, anormale), (anormale, anormale)]):
            sortie[k, v, :, i] = vi[i]
            sortie[k, v, :, j] = vj[j]
    return sortie


def doubles_differences(predire, profils_fold):
    """DD moyenne par paire, en log-odds.

    On ne mesure pas la DD en annees : la conversion du risque en age n'est pas lineaire
    en log-odds, si bien que meme la logistique simple aurait une DD non nulle en annees.
    """
    p, v, n, d = profils_fold.shape
    risques = np.asarray(predire(profils_fold.reshape(-1, d), np.ones((p * v * n, 9), dtype=np.float32)))
    risques = np.clip(risques.reshape(p, v, n), 1e-6, 1 - 1e-6)
    logit = np.log(risques / (1 - risques))
    return (logit[:, 3] - logit[:, 1] - logit[:, 2] + logit[:, 0]).mean(axis=1)


def resumer(valeurs):
    """valeurs : (5 folds, paires). Moyenne, extremes et stabilite de chaque paire."""
    resume = []
    for k, nom in enumerate(NOMS_PAIRES):
        v = valeurs[:, k]
        resume.append({"paire": nom, "moyenne": float(v.mean()), "min": float(v.min()),
                       "max": float(v.max()), "par_fold": v.tolist(),
                       "stable": bool((np.all(v > 0) or np.all(v < 0)) and abs(v.mean()) >= SEUIL_DD)})
    return resume


def tracer(resultats, modeles, chemin, nb=15):
    """Les nb paires les plus fortes dans les donnees : DD moyenne de chaque modele."""
    donnees = {r["paire"]: r for r in resultats["donnees"]["log_odds"]}
    ordre = sorted(donnees, key=lambda p: -abs(donnees[p]["moyenne"]))[:nb][::-1]
    fig, ax = plt.subplots(figsize=(10, 0.42 * nb + 1.5))
    decalages = np.linspace(-0.3, 0.3, len(modeles))
    for decalage, nom in zip(decalages, modeles):
        lignes = {r["paire"]: r for r in resultats[nom]["log_odds"]}
        x = [lignes[p]["moyenne"] for p in ordre]
        ax.scatter(x, np.arange(nb) + decalage, s=36, color=COULEURS[nom], label=NOMS[nom],
                   marker="D" if nom == "donnees" else "o", zorder=3)
    ax.axvline(0, color="#9c9c9c", linewidth=1)
    ax.set_yticks(range(nb), ordre)
    ax.set_xlabel("Double différence du log-odds (0 = pas d'interaction)")
    ax.set_title("Interactions apprises, moyenne sur les 5 folds")
    ax.grid(axis="x", color="#e5e5e5")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    fig.savefig(chemin, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--avec-tabpfn", action="store_true")
    parser.add_argument("--personnes", type=int, default=NB_PERSONNES, help="personnes par fold")
    parser.add_argument("--percentile", type=int, default=90,
                        help="valeur anormale (sensibilite : 75 au lieu de 90)")
    args = parser.parse_args()
    avec_tabpfn, nb_personnes, percentile = args.avec_tabpfn, args.personnes, args.percentile
    if avec_tabpfn:
        from scripts.analyse.bilans_partiels.analyser_imputation import par_morceaux
        from scripts.analyse.coherence.analyser_coherence_folds import charger_tabpfn_fold

    with open(CHEMIN_LOGISTIQUE) as fichier:
        C_donnees = json.load(fichier)["interactions"]["C_retenu"]
    X, y = charger(CHEMIN_TRAIN)
    mediane, anormale = valeurs_de_reference(X, percentile)
    modeles = ["donnees", "logistique", "mlp", "ft_transformer"] + (["tabpfn"] if avec_tabpfn else [])
    log_odds = {nom: [] for nom in modeles}
    rng = np.random.default_rng(GRAINE)
    debut = time.time()

    kfold = StratifiedKFold(n_splits=NOMBRE_FOLDS, shuffle=True, random_state=GRAINE)
    for num_fold, (idx_tr, idx_val) in enumerate(kfold.split(X, y), start=1):
        personnes = np.sort(rng.choice(idx_val, size=min(nb_personnes, len(idx_val)), replace=False))
        profils_fold = profils(X[personnes], mediane, anormale)
        predicteurs = charger_predicteurs_fold(num_fold)
        reference = construire("interactions", C_donnees).fit(X[idx_tr], y[idx_tr])
        predicteurs["donnees"] = lambda Xp, p: reference.predict_proba(Xp)[:, 1]
        if avec_tabpfn:
            predicteurs["tabpfn"] = par_morceaux(charger_tabpfn_fold(num_fold))
        for nom in modeles:
            log_odds[nom].append(doubles_differences(predicteurs[nom], profils_fold))
        print(f"  fold {num_fold}/{NOMBRE_FOLDS} : fait ({(time.time() - debut) / 60:.0f} min)", flush=True)

    resultats = {"nb_personnes_par_fold": nb_personnes, "percentile_anormal": percentile, "C_donnees": C_donnees,
                 "valeurs": {"mediane": mediane.tolist(), "anormale": anormale.tolist(), "colonnes": VARIABLES}}
    print(f"\n  {'modele':38s} {'interactions stables':>20s} {'|DD| moyenne':>13s} {'accord avec les donnees':>24s}")
    moyenne_donnees = np.mean(log_odds["donnees"], axis=0)
    for nom in modeles:
        valeurs = np.array(log_odds[nom])
        resume = resumer(valeurs)
        accord = float(np.corrcoef(valeurs.mean(axis=0), moyenne_donnees)[0, 1]) if nom not in ("donnees", "logistique") else None
        resultats[nom] = {"log_odds": resume,
                          "nb_stables": int(sum(r["stable"] for r in resume)),
                          "dd_absolue_moyenne": float(np.abs(valeurs.mean(axis=0)).mean()),
                          "correlation_avec_donnees": accord}
        texte_accord = f"{accord:+.2f}" if accord is not None else "-"
        print(f"  {NOMS[nom]:38s} {resultats[nom]['nb_stables']:>20d} {resultats[nom]['dd_absolue_moyenne']:>13.3f}"
              f" {texte_accord:>24s}")

    print("\n  Paires les plus fortes dans les donnees (DD en log-odds, * = stable sur les 5 folds) :")
    entete = "  " + f"{'paire':26s}" + "".join(f"{nom[:12]:>14s}" for nom in modeles)
    print(entete)
    lignes = {nom: {r["paire"]: r for r in resultats[nom]["log_odds"]} for nom in modeles}
    for paire in sorted(lignes["donnees"], key=lambda p: -abs(lignes["donnees"][p]["moyenne"]))[:15]:
        print("  " + f"{paire:26s}" + "".join(
            f"{lignes[nom][paire]['moyenne']:>13.3f}{'*' if lignes[nom][paire]['stable'] else ' '}" for nom in modeles))

    CHEMIN_SORTIE.parent.mkdir(parents=True, exist_ok=True)
    suffixe = ("_avec_tabpfn" if avec_tabpfn else "") + (f"_p{percentile}" if percentile != 90 else "")
    chemin_json = CHEMIN_SORTIE.with_name(CHEMIN_SORTIE.stem + suffixe + ".json")
    chemin_png = CHEMIN_SORTIE.with_name(CHEMIN_SORTIE.stem + suffixe + ".png")
    tracer(resultats, modeles, chemin_png)
    with open(chemin_json, "w") as fichier:
        json.dump(resultats, fichier, indent=2)
    print(f"\nResultats dans {chemin_json} et {chemin_png}")


if __name__ == "__main__":
    main()