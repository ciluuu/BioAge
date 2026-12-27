"""Calibration des 4 modeles finaux sur le test NHANES IV.

Remplace l'ancienne figure results/comparaison_globale/reliability_diagram_4_modeles.png,
faite avec les premieres versions des modeles. Rien n'est recalcule : les
predictions des modeles finaux sont relues dans probas_vs_manquants.npz
(produit par analyser_fiabilite.py, memes masques, memes graines).

Sorties :
    - risque predit et taux observe par tranche de risque (10 tranches de meme
      effectif, bilan complet) ;
    - risque moyen predit selon le nombre de biomarqueurs manquants ;
    - la figure de calibration (risque predit en abscisse, taux observe en ordonnee).
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from scripts.analyse.analyser_fiabilite import CHEMIN_TEST, MODELES, NIVEAUX_MANQUANTS, charger

DOSSIER = Path("results/fiabilite")
NB_TRANCHES = 10
NOMS = {"logistique": "Logistique", "mlp": "MLP", "ft_transformer": "FT-Transformer", "tabpfn": "TabPFN"}
COULEURS = {"logistique": "#257de0", "mlp": "#f47230", "ft_transformer": "#00b894", "tabpfn": "#f2a600"}


def tranches_de_risque(y, probas):
    """Risque predit moyen et taux observe dans chaque tranche de risque."""
    ordre = np.argsort(probas)
    return [{"predit": float(probas[idx].mean()), "observe": float(y[idx].mean()), "effectif": int(len(idx))}
            for idx in np.array_split(ordre, NB_TRANCHES)]


def tracer(y, complet, chemin):
    """Figure de calibration des 4 modeles, bilan complet."""
    fig, ax = plt.subplots(figsize=(6, 5.5))
    ax.plot([0, 1], [0, 1], color="#9c9c9c", linewidth=1, linestyle=":", label="Calibration parfaite")
    for nom in MODELES:
        observe, predit = calibration_curve(y, complet[nom], n_bins=NB_TRANCHES, strategy="quantile")
        ax.plot(predit, observe, color=COULEURS[nom], linewidth=2, marker="o", markersize=5,
                linestyle="--" if nom == "tabpfn" else "-", label=NOMS[nom])
    ax.set_xlabel("Risque de décès à 10 ans prédit")
    ax.set_ylabel("Taux de décès observé")
    ax.set_title("Calibration sur le test NHANES IV (bilan complet)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(color="#e5e5e5", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left")
    ax.text(0.98, 0.02, "Tranches de même effectif. TabPFN en pointillés : non entraîné sur nos données.",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=7, color="#666666")
    fig.tight_layout()
    fig.savefig(chemin, dpi=150)
    plt.close(fig)


def main():
    _, y = charger(CHEMIN_TEST)
    sauvegarde = np.load(DOSSIER / "probas_vs_manquants.npz")
    probas = {nom: sauvegarde[f"probas_{nom}"] for nom in MODELES}      # (niveaux, repetitions, n)
    complet = {nom: probas[nom][0, 0] for nom in MODELES}

    resultats = {"taux_observe": float(y.mean()), "modeles": {}}
    print(f"Taux de deces observe : {y.mean():.3f}\n")
    print(f"  {'modele':15s} {'risque moyen':>12s}  9e tranche (predit / observe)  10e tranche")
    for nom in MODELES:
        tranches = tranches_de_risque(y, complet[nom])
        risque_par_niveau = {int(k): float(probas[nom][i].mean()) for i, k in enumerate(NIVEAUX_MANQUANTS)}
        resultats["modeles"][nom] = {"risque_moyen": float(complet[nom].mean()), "tranches": tranches,
                                     "risque_moyen_par_nb_manquants": risque_par_niveau}
        t9, t10 = tranches[-2], tranches[-1]
        print(f"  {nom:15s} {complet[nom].mean():12.3f}  {t9['predit']:.1%} / {t9['observe']:.1%}"
              f"               {t10['predit']:.1%} / {t10['observe']:.1%}")

    print(f"\n  Risque moyen predit selon le nombre de manquants : "
          + "  ".join(f"{k:>5d}" for k in NIVEAUX_MANQUANTS))
    for nom in MODELES:
        valeurs = resultats["modeles"][nom]["risque_moyen_par_nb_manquants"]
        print(f"  {nom:15s}" + " " * 34 + "  ".join(f"{valeurs[k]:5.1%}" for k in NIVEAUX_MANQUANTS))

    tracer(y, complet, DOSSIER / "calibration_nhanes4.png")
    with open(DOSSIER / "calibration_nhanes4.json", "w") as fichier:
        json.dump(resultats, fichier, indent=2)
    print(f"\nResultats dans {DOSSIER / 'calibration_nhanes4.json'} et {DOSSIER / 'calibration_nhanes4.png'}")


if __name__ == "__main__":
    main()