# BioAge

Estimer son âge biologique à partir d'une simple prise de sang.

BioAge prédit le risque de décès à 10 ans à partir de l'âge, du sexe et de 9 biomarqueurs
sanguins, puis convertit ce risque en âge biologique avec la formule de PhenoAge (Levine, 2018).
Les modèles sont entraînés sur l'enquête américaine NHANES III (1988–1994) et testés sur
NHANES IV (1999–2004). Projet de Deep Learning, ENSISA.

## Fonctionnalités

- **Quatre modèles comparés avec le même protocole** : régression logistique, MLP,
  FT-Transformer (un token par biomarqueur) et TabPFN (modèle pré-entraîné).
- **Bilans incomplets acceptés** : âge, sexe et au moins 2 biomarqueurs, n'importe lesquels.
  Les manquants sont représentés explicitement dans chaque modèle.
- **Âge biologique avec une marge** : pour un bilan partiel, l'âge est calculé par imputation
  multiple (10 plus proches voisins dans NHANES III) ; la marge grandit quand moins de
  biomarqueurs sont saisis.
- **Évaluation complète** : classement (AUC), calibration (Brier, ECE), robustesse aux
  manquants, cohérence médicale, stabilité entre les folds.
- **Application Streamlit** (`app.py`).

Les 9 biomarqueurs : albumine, créatinine, glucose, CRP, lymphocytes, VGM, IDR,
phosphatases alcalines (PAL), leucocytes.

## Installation

Python 3.12 recommandé.

```bash
git clone https://github.com/ciluuu/BioAge.git
cd BioAge
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m scripts.donnees.preparer_donnees   # crée data/processed/train.csv et test.csv
```

Les données ne sont pas suivies par git (trop lourdes). Elles viennent des fichiers NHANES du
package R `BioAge`.

## Utilisation

Lancer l'application :

```bash
streamlit run app.py
```

Estimer l'âge d'une personne en Python, avec les biomarqueurs dont elle dispose :

```python
from src.prediction.imputation import charger_donneurs, estimer_age_personne
from src.prediction.prediction_lot import predire_lot_logistique

donneurs = charger_donneurs()          # une fois : la base de voisins (NHANES III)
resultat = estimer_age_personne(
    predire_lot_logistique, age=30, est_femme=1,
    valeurs={"glucose_mmol_L": 5.2, "crp_mg_L": 1.0},
    donneurs=donneurs,
)
print(resultat)   # age_biologique, marge, risque_10_ans, nb_biomarqueurs
```

## Structure du projet

```
BioAge/
├── app.py                     application Streamlit
├── src/                       code réutilisable, chaque module avec ses tests (tests/)
│   ├── biomarqueurs/          liste des biomarqueurs, unités, plages normales
│   ├── conversion/            risque à 10 ans -> âge biologique (formule PhenoAge)
│   ├── masquage/              tirage des biomarqueurs manquants
│   ├── logistique/ mlp/ ft_transformer/ tabpfn/   les quatre modèles
│   ├── prediction/            prédiction en lot et imputation par plus proches voisins
│   ├── evaluation/            métriques (ECE)
│   ├── phenoage/              formule PhenoAge
│   └── visualisation/         fonctions de graphiques
├── scripts/                   scripts à lancer, dans l'ordre ci-dessous
│   ├── donnees/               préparer, vérifier et explorer les données
│   ├── cross_validation/      validation croisée à 5 folds
│   ├── reglage/               réglage des hyperparamètres
│   ├── entrainement/          modèles finaux
│   └── analyse/
│       ├── fiabilite/         calibration, robustesse aux manquants, bootstrap, folds
│       ├── coherence/         effets des biomarqueurs, effet du sexe
│       ├── bilans_partiels/   bilans réalistes, décalage d'âge, imputation
│       └── tabpfn/            taille du contexte de TabPFN
├── results/                   résultats (JSON, figures), mêmes thèmes que scripts/analyse
├── models/                    modèles entraînés
└── data/                      données brutes et préparées (non suivies par git)
```

## Reproduire les résultats

Toutes les commandes se lancent depuis la racine du dépôt. Graine 42, mêmes folds et mêmes
masques pour tous les modèles ; le test NHANES IV ne sert jamais à choisir.

```bash
# 1. Données
python -m scripts.donnees.preparer_donnees
python -m scripts.donnees.verifier_donnees

# 2. Validation croisée
python -m scripts.cross_validation.cv_logistique
python -m scripts.cross_validation.cv_mlp
python -m scripts.cross_validation.cv_ft_pytorch          # 3 représentations des manquants
python -m scripts.cross_validation.cv_tabpfn              # long sur CPU

# 3. Réglage des hyperparamètres (même règle pour les trois)
python -m scripts.reglage.regler_hyperparametres --modele logistique
python -m scripts.reglage.regler_hyperparametres --modele mlp
python -m scripts.reglage.regler_hyperparametres --modele ft
python -m scripts.cross_validation.cv_sans_masque         # sans signal « manquant »

# 4. Modèles finaux (lisent la configuration retenue dans results/reglage/)
python -m scripts.entrainement.entrainer_logistique
python -m scripts.entrainement.entrainer_mlp
python -m scripts.entrainement.entrainer_ft_pytorch
python -m scripts.entrainement.entrainer_tabpfn

# 5. Analyses
python -m scripts.analyse.fiabilite.analyser_fiabilite          # long (TabPFN)
python -m scripts.analyse.fiabilite.tracer_auc_vs_manquants
python -m scripts.analyse.fiabilite.tracer_calibration_nhanes4
python -m scripts.analyse.fiabilite.bootstrap_nhanes4
python -m scripts.analyse.fiabilite.analyser_folds_cv
python -m scripts.analyse.fiabilite.tracer_figures_manquants
python -m scripts.analyse.coherence.analyser_coherence
python -m scripts.analyse.coherence.analyser_coherence_folds
python -m scripts.analyse.coherence.ecart_sexe_observe
python -m scripts.analyse.bilans_partiels.analyser_scenarios     # environ 3 h (TabPFN)
python -m scripts.analyse.bilans_partiels.diagnostic_decalage_age
python -m scripts.analyse.bilans_partiels.analyser_imputation --etude toutes   # environ 10 h avec TabPFN
```

Les étapes longues sont à lancer avec `systemd-inhibit` pour que l'ordinateur ne se mette pas
en veille. Les tests unitaires : `python -m pytest`.

### Fiabilité de l'âge biologique

```bash
# relit folds_cv.npz et probas_vs_manquants.npz (déjà dans le dépôt)
python -m scripts.analyse.fiabilite.calibration_sous_groupes
python -m scripts.analyse.fiabilite.apport_age_civil
python -m scripts.analyse.fiabilite.tester_terme_age_sexe
# recrée results/bilans_partiels/predictions_imputation.npz (non suivi par git), à lancer avant la comparaison
python -m scripts.analyse.bilans_partiels.analyser_imputation
python -m scripts.analyse.bilans_partiels.comparer_options_application
```

## Contribuer

1. Ouvrir une issue (Description, Pourquoi, Comportement attendu, Cas d'usage).
2. Créer une branche depuis `develop`, une branche par tâche.
3. Faire des commits courts et nommés selon leur rôle : `feat:`, `fix:`, `refactor:`, `chore:`.
4. Vérifier que `python -m pytest` passe.
5. Ouvrir une pull request vers `develop` (Quoi, Pourquoi, Comment tester, « Réalise #N »),
   relue par l'autre membre du binôme. `main` ne reçoit que les versions stables.

## Licence

À définir.