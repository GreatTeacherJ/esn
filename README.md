# Attrition au sein d'une ESN — Prédiction des départs

> Projet de machine learning visant à identifier les salariés à risque de quitter l'entreprise, à comprendre les facteurs associés et à fournir un outil d'aide à la décision aux équipes RH.

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![uv](https://img.shields.io/badge/uv-package%20manager-DE5FE9)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-boosting-189FDD)
![SHAP](https://img.shields.io/badge/SHAP-interpr%C3%A9tabilit%C3%A9-8A2BE2)

---

## Sommaire

- [Contexte](#contexte)
- [Objectifs](#objectifs)
- [Données](#données)
- [Méthodologie](#méthodologie)
- [Résultats](#résultats)
- [Structure du projet](#structure-du-projet)
- [Installation et reproduction](#installation-et-reproduction)
- [Rapports et présentation](#rapports-et-présentation)
- [Limites et précautions](#limites-et-précautions)
- [Perspectives](#perspectives)
- [Auteur](#auteur)

---

## Contexte

Dans une **ESN (Entreprise de Services du Numérique)**, le départ d'un collaborateur représente un coût important : perte de compétences, recrutement, montée en charge, désorganisation des missions. Anticiper ces départs permet aux RH de mettre en place des actions préventives ciblées plutôt que de subir les démissions.

Ce projet construit une chaîne complète de machine learning à partir de trois sources de données RH :

1. **SIRH** — profil, poste, rémunération, ancienneté ;
2. **Évaluations** — signaux de performance et d'évolution ;
3. **Sondage interne** — satisfaction, mobilité, engagement.

L'objectif est double : **prédire** le risque de départ et **expliquer** les facteurs qui influencent cette prédiction.

---

## Objectifs

- Consolider et nettoyer trois sources de données RH hétérogènes.
- Réaliser une analyse exploratoire orientée métier.
- Comparer plusieurs familles de modèles de classification.
- Gérer le déséquilibre de classe et optimiser les hyperparamètres.
- Choisir un seuil de décision adapté au coût métier des faux négatifs.
- Interpréter les prédictions avec **SHAP**, au niveau global et individuel.
- Formuler des recommandations RH actionnables et prudentes.

---

## Données

Le projet s'appuie sur **1 470 salariés**, avec **une ligne par employé** et **24 variables explicatives** après préparation.

| Fichier | Source | Contenu principal |
| --- | --- | --- |
| `extrait_sirh.csv` | Système d'Information RH | Âge, genre, revenu, département, poste, ancienneté, expériences |
| `extrait_eval.csv` | Système d'évaluation | Satisfactions, niveau hiérarchique, heures supplémentaires, augmentation |
| `extrait_sondage.csv` | Sondage interne | Participation PEE, formations, distance, éducation, mobilité, **cible** |

### Variable cible

`a_quitte_l_entreprise` est une variable binaire :

- `0` : le salarié est resté ;
- `1` : le salarié a quitté l'entreprise.

**Répartition : 237 départs sur 1 470 salariés, soit environ 16,1 %.** Le problème est donc **fortement déséquilibré**, ce qui rend l'accuracy seule trompeuse : un modèle prédisant toujours « reste » obtiendrait déjà ~83,9 % d'accuracy sans détecter aucun départ.

> **Point de vigilance métier** : la cible indique qu'un salarié a quitté l'entreprise, mais ne distingue pas la nature de la rupture (démission, licenciement, rupture conventionnelle). Le modèle prédit donc l'attrition au sens large, pas uniquement la démission volontaire.

---

## Méthodologie

### 1. Préparation des données

- Extraction de l'identifiant employé depuis `eval_number` et `code_sondage`.
- Conversion de l'augmentation salariale (`"11 %"`) en variable numérique.
- Suppression des colonnes constantes ou non informatives :
  - `note_evaluation_precedente`, `note_evaluation_actuelle` ;
  - `nombre_heures_travailless`, `annee_experience_totale` ;
  - `nombre_employee_sous_responsabilite`, `ayant_enfants`.
- Encodage binaire de `genre`, `heure_supplementaires` et de la cible.
- One-hot encoding des variables catégorielles (`departement`, `poste`, `statut_marital`, `domaine_etude`, `frequence_deplacement`).
- Standardisation pour la régression logistique.
- Transformation `log1p` des variables fortement asymétriques (revenu, distance, anciennetés, etc.).
- Analyse des corrélations de Pearson et suppression des variables redondantes (`|corr| > 0,7`).

### 2. Analyse exploratoire

- Distribution de la cible et déséquilibre de classe.
- Comparaison des profils « départ » / « reste » par violons et histogrammes.
- Tests de **Mann-Whitney U** avec correction de Bonferroni pour les variables continues et ordinales.
- Matrice de corrélation et identification des redondances métier.

### 3. Modélisation

Cinq modèles sont comparés à chaque génération :

- **Random Forest**
- **XGBoost**
- **LightGBM**
- **Régression logistique**
- **Dummy Classifier** (baseline)

Évaluation par **validation croisée stratifiée à 5 plis** (`StratifiedKFold`, `shuffle=True`, `random_state=42`) sur le jeu d'entraînement uniquement. Le jeu de test (20 %) reste isolé jusqu'à l'évaluation finale.

Métriques suivies : **precision, recall, F1, ROC-AUC, balanced accuracy** et une métrique custom moyennant les taux de vrais positifs et vrais négatifs.

### 4. Générations successives

| Génération | Description |
| --- | --- |
| 1 | Modèles avec paramètres par défaut |
| 2 | Gestion du déséquilibre par pondération des classes |
| 3 | Suppression des variables fortement corrélées |
| 4 | Sélection des variables les plus importantes via SHAP (> 0,15) |
| 5 | Hyperparamètres optimisés avec **Optuna** sur le dataset complet |
| 6 | Hyperparamètres optimisés + dataset réduit par SHAP |

### 5. Optimisation des hyperparamètres

**Optuna** est utilisé avec **100 essais** par modèle, en maximisant la **balanced accuracy** en validation croisée. Les espaces de recherche couvrent notamment :

- XGBoost : `n_estimators`, `max_depth`, `learning_rate`, `subsample`, `colsample_bytree` ;
- Random Forest : `n_estimators`, `max_depth`, `min_samples_split`, `min_samples_leaf`, `max_features`, `criterion` ;
- LightGBM : `n_estimators`, `max_depth`, `num_leaves`, `learning_rate`, `min_child_samples` ;
- Régression logistique : `C`, `l1_ratio` (solver `saga`).

> L'optimisation est désactivée par défaut (`RUN_ALL = False`) car elle est coûteuse en calcul. Passer `RUN_ALL = True` dans le notebook pour la reproduire.

### 6. Seuil de décision et interprétabilité

- Balayage des seuils de probabilité de 0 à 1 et suivi de la **balanced accuracy**.
- Choix d'un seuil de **0,38** privilégiant le **recall**, car un faux négatif (départ non détecté) coûte plus cher qu'une alerte à vérifier.
- Interprétation **SHAP** :
  - `beeswarm` et importance globale ;
  - dépendances par variable ;
  - `waterfall` et `force plot` pour expliquer un salarié individuellement.

---

## Résultats

### Validation croisée — génération 6

| Modèle | Precision | Recall | F1 | ROC-AUC | Balanced accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| **XGBoost** | **0,5054** | **0,6632** | **0,5710** | **0,8291** | **0,7672** |
| Random Forest | 0,4762 | 0,6263 | 0,5397 | 0,8047 | 0,7462 |
| LightGBM | 0,4624 | 0,6421 | 0,5343 | 0,8316 | 0,7480 |
| Régression logistique | 0,3766 | 0,7526 | 0,5011 | 0,8157 | 0,7561 |
| Dummy Classifier | 0,1621 | 0,5000 | 0,2448 | 0,5000 | 0,5010 |

**XGBoost** est retenu pour son meilleur compromis entre détection des départs (recall) et limitation des fausses alertes (precision). La régression logistique détecte davantage de départs mais génère beaucoup plus de faux positifs.

> Note : la présentation met en avant la génération 6, tandis que la cellule d'évaluation finale du notebook utilise la génération 5. Les deux configurations sont très proches et conduisent à la même conclusion.

### Évaluation finale sur le jeu de test

| Seuil | Recall | Balanced accuracy |
| ---: | ---: | ---: |
| **0,38** | **0,7872** | **0,7681** |
| 0,50 | 0,5745 | 0,7022 |

Le seuil de 38 % augmente nettement le recall, au prix d'une précision plus faible. Ce choix est assumé : l'alerte RH est un **point de départ pour un échange**, pas une décision automatique.

### Facteurs de risque identifiés par SHAP

| Signal | Lecture |
| --- | --- |
| **Heures supplémentaires** | Plus d'heures supplémentaires → risque plus élevé (54 % des départs concernés) |
| **Participation PEE** | Plus de participation → risque plus faible (65 % des départs ont 0 participation) |
| **Revenu mensuel** | Revenu plus faible → risque plus élevé (4 204 € en moyenne pour les départs contre 6 007 € pour ceux qui restent) |
| **Âge** | Salariés plus jeunes → risque plus élevé (32 ans en moyenne contre 37 ans) |
| **Ancienneté** | Moins d'ancienneté → risque plus élevé (4,9 ans contre 7,4 ans) |
| **Distance domicile-travail** | Distance plus grande → risque plus élevé (11 km contre 8 km) |
| **Satisfaction / environnement** | Niveaux de satisfaction associés au départ |
| **Département** | Le consulting présente moins de départs |

> Ces relations sont **des associations apprises par le modèle**, pas des relations causales. Elles doivent être confrontées au contexte métier et à des analyses complémentaires.

---

## Structure du projet

```text
esn/
├── src/
│   ├── esn/
│   │   └── __init__.py              # Point d'entrée du package (placeholder)
│   └── app/
│       ├── data.ipynb               # Notebook principal : EDA, modélisation, SHAP
│       └── data/
│           ├── extrait_eval.csv     # Données d'évaluation
│           ├── extrait_sirh.csv     # Données SIRH
│           └── extrait_sondage.csv  # Données de sondage (cible incluse)
├── rapport IA/
│   ├── rapport_code_ml_rh.md        # Rapport pédagogique sur le code ML
│   └── rapport_shap_best_estimator.md
├── presentation/
│   └── presentation_attrition_employes.pptx
├── AGENDA.md                        # Plan de travail et description de l'infrastructure
├── pyproject.toml                   # Dépendances et configuration du projet
├── uv.lock                          # Verrouillage des dépendances
├── .python-version                  # Python 3.13
└── README.md
```

---

## Installation et reproduction

### Prérequis

- [uv](https://docs.astral.sh/uv/) (gestionnaire de paquets et d'environnements)
- Python 3.13 (uv peut l'installer automatiquement)

### Installation

```bash
git clone https://github.com/GreatTeacherJ/esn.git
cd esn
uv sync
```

Si le projet est déjà présent localement :

```bash
cd "Mission_ESN/esn"
uv sync
```

### Lancer le notebook

```bash
uv run jupyter lab
```

Ouvrir ensuite `src/app/data.ipynb`. Le notebook charge les CSV via des chemins relatifs (`data/...`) : il doit donc être exécuté depuis son propre dossier.

### Reproduire l'optimisation Optuna

Dans la première cellule du notebook :

```python
RUN_ALL = True   # False par défaut pour éviter les calculs longs
```

L'optimisation lance **100 essais par modèle** et peut prendre plusieurs dizaines de minutes selon la machine.

### Point d'entrée CLI

Le package expose une commande `esn`, actuellement un simple placeholder :

```bash
uv run esn
# Hello from esn!
```

---

## Rapports et présentation

- [Rapport pédagogique — comparaison de modèles ML RH](<rapport IA/rapport_code_ml_rh.md>) : explication détaillée du split, de la validation croisée et de l'AUC-PR.
- [Rapport SHAP](<rapport IA/rapport_shap_best_estimator.md>) : bonnes pratiques d'utilisation de SHAP sur le jeu de test.
- [Présentation](presentation/presentation_attrition_employes.pptx) : synthèse métier, résultats et recommandations.
- [AGENDA.md](AGENDA.md) : plan de travail et description de l'infrastructure.

---

## Limites et précautions

- **Cible imparfaite** : `a_quitte_l_entreprise` ne distingue pas démission, licenciement et rupture conventionnelle.
- **Faible volume** : 1 470 observations, dont seulement 237 positifs, ce qui limite la robustesse de certaines estimations.
- **Déséquilibre de classe** : les métriques doivent être lues avec prudence ; l'accuracy seule est trompeuse.
- **Absence de validation temporelle** : une validation sur des périodes futures serait plus proche des conditions réelles de production.
- **Corrélation ≠ causalité** : SHAP explique le score du modèle, pas le mécanisme réel du départ.
- **Seuil métier** : le seuil de 0,38 est un choix de compromis, à réévaluer selon le coût réel des faux positifs et des faux négatifs.
- **Équité et confidentialité** : les variables RH peuvent induire des biais ; un contrôle de fairness et une gouvernance des données sont indispensables avant tout usage opérationnel.

---

## Perspectives

- Mettre en place une **validation temporelle** et un suivi de la dérive du modèle (data drift).
- Ajouter une **calibration des probabilités** pour rendre les scores plus interprétables.
- Étudier l'**équité** du modèle par genre, âge, département ou ancienneté.
- Développer un **tableau de bord RH** (Streamlit / API) restituant le risque et les facteurs explicatifs.
- Intégrer une **analyse coût-bénéfice** pour optimiser directement le seuil de décision.
- Enrichir les données avec des signaux temporels (évolution de la satisfaction, mobilité, entretiens).

---

## Auteur

Projet pédagogique réalisé par **Jérémy Blasco** dans le cadre d'une formation en intelligence artificielle.

Dépôt : [github.com/GreatTeacherJ/esn](https://github.com/GreatTeacherJ/esn)
