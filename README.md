# BioAge

Estimer son âge biologique à partir d'une prise de sang, même incomplète.

BioAge est un projet de Deep Learning (ENSISA). À partir de l'âge, du sexe et de quelques
analyses de sang, un modèle d'IA prédit le risque de décès dans les 10 ans. Ce risque est
ensuite traduit en âge : votre âge biologique est l'âge d'une personne moyenne qui a le même
risque que vous.

> **Avertissement.** BioAge est un outil pédagogique et de prévention. Ce n'est pas un
> dispositif médical et il ne remplace pas l'avis d'un médecin.

## Sommaire

- [Pourquoi BioAge](#pourquoi-bioage)
- [Fonctionnalités](#fonctionnalités)
- [État du projet](#état-du-projet)
- [Installation](#installation)
- [Utilisation](#utilisation)
- [Résultats principaux](#résultats-principaux)
- [Reproduire les résultats](#reproduire-les-résultats)
- [Structure du projet](#structure-du-projet)
- [Tests](#tests)
- [Contribuer](#contribuer)
- [Auteurs](#auteurs)
- [Références](#références)
- [Licence](#licence)

## Pourquoi BioAge

La méthode de référence, PhenoAge (Levine, 2018), calcule l'âge biologique en deux étapes :

1. une formule fixe calcule le risque de décès à 10 ans à partir de l'âge et de 9 biomarqueurs ;
2. ce risque est converti en âge.

L'étape 1 exige les 9 biomarqueurs. Or une prise de sang courante n'en contient souvent
qu'une partie. **BioAge remplace l'étape 1 par un modèle d'IA qui accepte un bilan incomplet
et tient compte du sexe.** L'étape 2, la conversion du risque en âge, est conservée.

Les 9 biomarqueurs : albumine, créatinine, glucose, CRP, lymphocytes, VGM, IDR,
phosphatases alcalines (PAL), leucocytes.

## Fonctionnalités

- **Bilans incomplets acceptés** : âge, sexe et au moins 2 biomarqueurs, n'importe lesquels.
- **Âge avec une marge** : les analyses manquantes sont complétées 10 fois à partir des
  10 personnes les plus ressemblantes de la base (imputation multiple). L'âge affiché est la
  moyenne des 10 âges obtenus, la marge leur écart-type.
- **Quatre modèles comparés avec le même protocole** : régression logistique, MLP,
  FT-Transformer (un token par biomarqueur) et TabPFN (modèle pré-entraîné).
- **Évaluation complète** : classement (AUC), justesse des risques (Brier, ECE),
  robustesse aux manquants, cohérence médicale, stabilité entre les folds, test sur une
  cohorte plus récente.
- **Application web Streamlit** (`app.py`).

## État du projet

| Partie | État |
|---|---|
| Données, modèles, validation croisée | terminé |
| Analyses (fiabilité, bilans partiels, interactions) | terminé |
| Choix du modèle final et branchement de la prédiction | en cours (#10) |
| Interface de l'application | à faire (#11) |
| Mise en ligne | à faire (#12) |

## Installation

**Prérequis** : Python 3.12, git. Un GPU n'est pas nécessaire ; les étapes avec TabPFN
sont longues sur CPU.

```bash
git clone https://github.com/ciluuu/BioAge.git
cd BioAge
python -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

**Données.** Elles ne sont pas suivies par git (trop lourdes). Ce sont les fichiers NHANES
du package R [`BioAge`](https://github.com/dayoonkwon/BioAge) (Kwon et Belsky, 2021).
Placez `NHANES3.rda` et `NHANES4.rda` dans `data/raw/`, puis lancez :

```bash
python -m scripts.donnees.preparer_donnees   # crée data/processed/train.csv et test.csv
```

Ce script garde les personnes suivies au moins 10 ans (ou décédées avant), avec les
9 biomarqueurs mesurés (cas complets). Pour NHANES IV, il garde les vagues 1 à 3.

## Utilisation

Lancer l'application :

```bash
streamlit run app.py
```

Estimer l'âge d'une personne en Python, avec les biomarqueurs dont elle dispose :

```python
from src.prediction.imputation import charger_donneurs, estimer_age_personne
from src.prediction.prediction_lot import predire_lot_logistique

donneurs = charger_donneurs()          # une fois : la base des personnes de référence (NHANES III)
resultat = estimer_age_personne(
    predire_lot_logistique, age=30, est_femme=1,
    valeurs={"glucose_mmol_L": 5.2, "crp_mg_L": 1.0},
    donneurs=donneurs,
)
print(resultat)   # age_biologique, marge, risque_10_ans, nb_biomarqueurs
```

## Résultats principaux

Modèles entraînés sur NHANES III (1988–1994, 12 819 personnes), testés une seule fois sur
NHANES IV (vagues 1 à 3, 1999–2004, 11 688 personnes), jamais utilisé pour choisir.

| Modèle | AUC test (bilan complet) | Brier test |
|---|---|---|
| Régression logistique | 0,906 | 0,063 |
| MLP | 0,906 | 0,065 |
| FT-Transformer | 0,904 | 0,066 |
| TabPFN | 0,907 | 0,065 |
| Âge et sexe seulement | 0,891 | — |

- Les quatre modèles classent presque aussi bien les uns que les autres, et tous mieux qu'un
  modèle qui ne connaît que l'âge et le sexe.
- Avec un bilan partiel, l'imputation multiple ramène le décalage de l'âge à environ
  −0,1 an ; la marge contient le bon âge environ 2 fois sur 3.
- L'apprentissage profond n'apporte pas de gain net : la régression logistique est la mieux
  calibrée sur la nouvelle cohorte et la plus stable.

Le détail est dans `results/` et dans le rapport du projet.

## Reproduire les résultats

Toutes les commandes se lancent depuis la racine du dépôt. Graine 42, mêmes folds et mêmes
masques pour tous les modèles.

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
python -m scripts.analyse.tabpfn.essai_contexte_tabpfn      # taille du contexte de TabPFN
python -m scripts.analyse.tabpfn.comparer_contextes_tabpfn

# 4. Modèles finaux (lisent la configuration retenue dans results/reglage/)
python -m scripts.entrainement.entrainer_logistique
python -m scripts.entrainement.entrainer_mlp
python -m scripts.entrainement.entrainer_ft_pytorch
python -m scripts.entrainement.entrainer_tabpfn

# 5. Fiabilité
python -m scripts.analyse.fiabilite.analyser_fiabilite          # long (TabPFN)
python -m scripts.analyse.fiabilite.tracer_auc_vs_manquants
python -m scripts.analyse.fiabilite.tracer_calibration_nhanes4
python -m scripts.analyse.fiabilite.bootstrap_nhanes4
python -m scripts.analyse.fiabilite.analyser_folds_cv
python -m scripts.analyse.fiabilite.tracer_figures_manquants

# 6. Cohérence
python -m scripts.analyse.coherence.analyser_coherence
python -m scripts.analyse.coherence.analyser_coherence_folds
python -m scripts.analyse.coherence.ecart_sexe_observe

# 7. Bilans partiels et imputation
python -m scripts.analyse.bilans_partiels.analyser_scenarios     # environ 3 h (TabPFN)
python -m scripts.analyse.bilans_partiels.diagnostic_decalage_age
python -m scripts.analyse.bilans_partiels.analyser_imputation --etude toutes   # environ 10 h avec TabPFN

# 8. Interactions entre biomarqueurs
python -m scripts.analyse.interactions.analyser_correlations
python -m scripts.analyse.interactions.analyser_interactions_logistique
python -m scripts.analyse.interactions.analyser_interactions_modeles

# 9. Fiabilité de l'âge (relisent les prédictions des étapes 5 et 7)
python -m scripts.analyse.fiabilite.calibration_sous_groupes
python -m scripts.analyse.fiabilite.apport_age_civil
python -m scripts.analyse.fiabilite.tester_terme_age_sexe
python -m scripts.analyse.bilans_partiels.comparer_options_application
```

Les étapes longues sont à lancer avec `systemd-inhibit` pour que l'ordinateur ne se mette
pas en veille.

## Structure du projet

```
BioAge/
├── app.py                     application Streamlit
├── src/                       code réutilisable, testé dans tests/
│   ├── biomarqueurs/          liste des biomarqueurs, unités, plages normales
│   ├── conversion/            risque à 10 ans -> âge biologique
│   ├── masquage/              tirage des biomarqueurs manquants
│   ├── logistique/ mlp/ ft_transformer/ tabpfn/   les quatre modèles
│   ├── prediction/            prédiction en lot et imputation par plus proches voisins
│   ├── evaluation/            métriques (ECE)
│   ├── phenoage/              formule PhenoAge d'origine
│   └── visualisation/         fonctions de graphiques
├── scripts/                   scripts à lancer, dans l'ordre de la section précédente
│   ├── donnees/               préparer, vérifier et explorer les données
│   ├── cross_validation/      validation croisée à 5 folds
│   ├── reglage/               réglage des hyperparamètres
│   ├── entrainement/          modèles finaux
│   └── analyse/
│       ├── fiabilite/         calibration, robustesse aux manquants, bootstrap, folds
│       ├── coherence/         effets des biomarqueurs, effet du sexe
│       ├── bilans_partiels/   bilans réalistes, décalage d'âge, imputation
│       ├── interactions/      corrélations et interactions entre biomarqueurs
│       └── tabpfn/            taille du contexte de TabPFN
├── tests/                     tests unitaires (pytest)
├── results/                   résultats (JSON, figures), mêmes thèmes que scripts/analyse
├── models/                    modèles entraînés
└── data/                      données brutes et préparées (non suivies par git)
```

## Tests

```bash
python -m pytest
```

## Contribuer

1. Ouvrir une issue : Description, Pourquoi, Comportement attendu, Cas d'usage.
2. Créer une branche depuis `develop`, une branche par tâche.
3. Faire des commits courts, nommés selon leur rôle : `feat:`, `fix:`, `refactor:`,
   `docs:`, `chore:`.
4. Vérifier que `python -m pytest` passe.
5. Ouvrir une pull request vers `develop` (Quoi, Pourquoi, Comment tester, « Réalise #N »),
   relue par l'autre membre du binôme. `main` ne reçoit que les versions stables.

Ne jamais commiter de données (`data/`) ni de gros fichiers de prédictions (`*.npz`).

## Auteurs

Sakithyan et Lucie, ENSISA.

## Références

- Levine M. E. *et al.* (2018). An epigenetic biomarker of aging for lifespan and healthspan. *Aging*.
- Kwon D., Belsky D. W. (2021). A toolkit for quantification of biological age from blood chemistry and organ function test data: BioAge. *GeroScience*.
- Gorishniy Y. *et al.* (2021). Revisiting Deep Learning Models for Tabular Data. *NeurIPS*.
- Hollmann N. *et al.* (2025). Accurate predictions on small data with a tabular foundation model. *Nature*.
- Données : National Health and Nutrition Examination Survey (NHANES), CDC.

## Licence

Code sous licence MIT (voir [`LICENSE`](LICENSE)). Les données NHANES sont publiques et
restent soumises aux conditions de leur source (CDC).