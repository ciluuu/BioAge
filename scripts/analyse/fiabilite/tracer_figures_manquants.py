"""Figures de robustesse aux biomarqueurs manquants, pour le rapport.

Relit les résultats déjà calculés (aucun modèle n'est relancé) et trace :
- NHANES III, prédictions hors fold : risque moyen, AUC, Brier, ECE ;
- NHANES IV (test) : AUC, Brier, ECE ;
- stabilité : écart-type de l'âge prédit entre les 5 modèles de fold.

Les quatre modèles sont évalués sur les mêmes personnes, avec les mêmes
masques et les mêmes métriques. Seule leur façon de gérer les manquants
diffère, et la figure l'indique : trait plein pour les trois modèles
entraînés avec des biomarqueurs masqués, pointillés pour TabPFN, qui
reçoit des NaN avec un contexte de personnes complètes.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

DOSSIER = Path("results/fiabilite")

# nom dans les JSON : (nom affiché, couleur, style de trait, marqueur)
MODELES = {
    "logistique": ("Logistique", "tab:blue", "-", "o"),
    "mlp": ("MLP", "tab:orange", "-", "o"),
    "ft_transformer": ("FT-Transformer", "tab:green", "-", "o"),
    "tabpfn": ("TabPFN", "tab:red", "--", "s"),
}
AUC_AGE_SEUL = 0.8869  # logistique sur l'âge seul, test NHANES IV
NOTE = (
    "Mêmes personnes, mêmes masques et mêmes métriques pour les 4 modèles.\n"
    "Trait plein : modèle entraîné avec des biomarqueurs masqués.   "
    "Pointillés : TabPFN, sans entraînement, NaN natifs (contexte de personnes complètes)."
)


def tracer_panneau(ax, disponibles, series, titre):
    """Trace une métrique pour les quatre modèles.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Panneau où tracer.
    disponibles : list of int
        Nombre de biomarqueurs disponibles (9 à 2).
    series : dict
        Nom du modèle -> liste des valeurs, dans l'ordre de `disponibles`.
    titre : str
        Titre du panneau.
    """
    for nom, valeurs in series.items():
        etiquette, couleur, trait, marqueur = MODELES[nom]
        ax.plot(disponibles, valeurs, color=couleur, linestyle=trait,
                marker=marqueur, linewidth=2, markersize=6)
    ax.set_title(titre)
    ax.set_xlabel("Biomarqueurs disponibles")
    ax.set_xticks(disponibles)
    ax.invert_xaxis()  # de 9 (complet) à 2 (minimum)
    ax.grid(alpha=0.3)


def ajouter_legende(fig, lignes_en_plus=()):
    """Ajoute la légende commune et la note de lecture sous la figure.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure à compléter.
    lignes_en_plus : sequence of (Line2D, str)
        Repères à ajouter à la légende (taux observé, âge seul...).
    """
    poignees = [
        Line2D([], [], color=c, linestyle=t, marker=m, linewidth=2)
        for _, c, t, m in MODELES.values()
    ]
    etiquettes = [e for e, _, _, _ in MODELES.values()]
    for ligne, texte in lignes_en_plus:
        poignees.append(ligne)
        etiquettes.append(texte)

    fig.legend(poignees, etiquettes, loc="lower center",
               ncol=len(poignees), frameon=False, bbox_to_anchor=(0.5, 0.07))
    fig.text(0.5, 0.0, NOTE, ha="center", va="bottom", fontsize=9, color="0.3")


def figure_nhanes3():
    """Figure NHANES III : prédictions hors fold de la validation croisée."""
    with open(DOSSIER / "folds_cv.json") as fichier:
        resultats = json.load(fichier)

    disponibles = [9 - k for k in resultats["niveaux_manquants"]]
    calibration = resultats["calibration_hors_fold"]
    taux = resultats["taux_observe_train"]

    fig, axes = plt.subplots(1, 4, figsize=(17, 5.2))
    panneaux = [
        ("risque_moyen", "Risque moyen prédit"),
        ("auc", "AUC (plus haut = mieux)"),
        ("brier", "Brier (plus bas = mieux)"),
        ("ece", "ECE (plus bas = mieux)"),
    ]
    for ax, (cle, titre) in zip(axes, panneaux):
        series = {nom: calibration[nom][cle] for nom in MODELES}
        tracer_panneau(ax, disponibles, series, titre)
    axes[0].axhline(taux, color="0.4", linestyle=":", linewidth=1.5)

    repere = Line2D([], [], color="0.4", linestyle=":", linewidth=1.5)
    ajouter_legende(fig, [(repere, f"taux de décès observé ({taux:.3f})")])
    fig.suptitle("NHANES III, prédictions hors fold : robustesse aux biomarqueurs manquants")
    fig.tight_layout(rect=(0, 0.16, 1, 1))
    fig.savefig(DOSSIER / "manquants_nhanes3.png", dpi=150)
    plt.close(fig)


def figure_nhanes4():
    """Figure NHANES IV : test externe, 5 tirages de masques par niveau."""
    with open(DOSSIER / "auc_vs_manquants.json") as fichier:
        resultats = json.load(fichier)

    metriques = resultats["metriques"]["tous"]
    disponibles = list(range(9, 1, -1))

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 5.2))
    panneaux = [
        ("auc", "AUC (plus haut = mieux)"),
        ("brier", "Brier (plus bas = mieux)"),
        ("ece", "ECE (plus bas = mieux)"),
    ]
    for ax, (cle, titre) in zip(axes, panneaux):
        series = {nom: metriques[nom][cle]["moyenne"] for nom in MODELES}
        tracer_panneau(ax, disponibles, series, titre)
    axes[0].axhline(AUC_AGE_SEUL, color="0.4", linestyle=":", linewidth=1.5)

    repere = Line2D([], [], color="0.4", linestyle=":", linewidth=1.5)
    ajouter_legende(fig, [(repere, f"âge seul ({AUC_AGE_SEUL:.3f})")])
    fig.suptitle("NHANES IV (test) : robustesse aux biomarqueurs manquants")
    fig.tight_layout(rect=(0, 0.16, 1, 1))
    fig.savefig(DOSSIER / "manquants_nhanes4.png", dpi=150)
    plt.close(fig)


def figure_incertitude():
    """Figure de stabilité : écart-type médian de l'âge entre les 5 folds."""
    with open(DOSSIER / "folds_cv.json") as fichier:
        incertitude = json.load(fichier)["incertitude_test"]

    fig, ax = plt.subplots(figsize=(8, 4.8))
    largeur = 0.38
    for i, nom in enumerate(MODELES):
        etiquette, couleur, _, _ = MODELES[nom]
        complet = incertitude[nom]["0_manquants"]["ecart_type_median"]
        reduit = incertitude[nom]["7_manquants"]["ecart_type_median"]
        ax.bar(i - largeur / 2, complet, largeur, color=couleur)
        ax.bar(i + largeur / 2, reduit, largeur, color=couleur, alpha=0.45,
               hatch="//", edgecolor="white")
        ax.text(i - largeur / 2, complet + 0.08, f"{complet:.1f}", ha="center", fontsize=9)
        ax.text(i + largeur / 2, reduit + 0.08, f"{reduit:.1f}", ha="center", fontsize=9)

    ax.set_xticks(range(len(MODELES)))
    ax.set_xticklabels([e for e, _, _, _ in MODELES.values()])
    ax.set_ylabel("Écart-type médian de l'âge (années)")
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)

    poignees = [
        plt.Rectangle((0, 0), 1, 1, facecolor="0.4"),
        plt.Rectangle((0, 0), 1, 1, facecolor="0.4", alpha=0.45, hatch="//", edgecolor="white"),
    ]
    ax.legend(poignees, ["9 biomarqueurs", "2 biomarqueurs"], frameon=False)
    ax.set_title("Stabilité de l'âge prédit entre les 5 modèles de fold (test NHANES IV)")
    fig.tight_layout()
    fig.savefig(DOSSIER / "incertitude_folds.png", dpi=150)
    plt.close(fig)


def main():
    figure_nhanes3()
    figure_nhanes4()
    figure_incertitude()
    print(f"Figures enregistrées dans {DOSSIER} "
          "(manquants_nhanes3.png, manquants_nhanes4.png, incertitude_folds.png)")


if __name__ == "__main__":
    main()