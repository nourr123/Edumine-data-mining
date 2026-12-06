# EduMine

**Comprendre et anticiper la réussite des élèves par la fouille de données**

Mini-projet Data Mining · Application web + expérimentation

| | |
|---|---|
| **Étudiants** | NOM Prénom · NOM Prénom · NOM Prénom |
| **Classe** | à compléter |
| **Algorithmes** | K-means (+ CAH), Apriori, Régression linéaire multiple |
| **Outils** | Python, pandas, scikit-learn, Streamlit, Plotly |

![Simulateur](docs/screenshots/5_simulateur.png)

---

## Sommaire

1. [Le sujet](#1-le-sujet)
2. [Les données](#2-les-données)
3. [Démarche et algorithmes](#3-démarche-et-algorithmes)
4. [Résultats](#4-résultats)
5. [Installation](#5-installation)
6. [Utilisation](#6-utilisation)
7. [Structure du dépôt](#7-structure-du-dépôt)
8. [Limites et pistes](#8-limites-et-pistes)

---

## 1. Le sujet

Un élève en échec en fin d'année, c'est souvent un élève dont les signaux étaient visibles bien avant : échecs passés, peu de travail, beaucoup de sorties, pas de projet d'études. La question du projet :

> **Peut-on repérer les élèves à risque, et dire pourquoi, avant que les notes ne tombent ?**

Pour y répondre on combine trois techniques vues en cours, chacune répondant à une sous-question :

| Question | Technique | Chapitre |
|---|---|---|
| Quels *types* d'élèves existe-t-il ? | Clustering K-means (comparé à la CAH) | Ch. 4 |
| Quelles *combinaisons* de facteurs mènent à l'échec ? | Règles d'association, Apriori | Ch. 5 |
| Quelle *note* peut-on prévoir, et à quel moment ? | Régression linéaire multiple | Ch. 3 |

Le tout est réuni dans une application web, avec un **simulateur** : on décrit un élève, l'application le classe dans un profil, estime sa note finale et affiche les règles qui le concernent.

## 2. Les données

Jeu de données public **Student Performance** (UCI Machine Learning Repository, Cortez & Silva, 2008), licence CC BY 4.0.

- 2 lycées portugais, 2 matières : mathématiques (395 élèves) et portugais (649 élèves), soit **1 044 lignes**
- 30 variables : contexte familial, temps d'étude, échecs passés, sorties, consommation d'alcool, absences, etc.
- 3 notes sur 20 : `G1` (1er trimestre), `G2` (2e trimestre), `G3` (note finale)
- Cible : **réussite si G3 ≥ 10** → 78 % de réussite (67 % en maths, 85 % en portugais)

Les fichiers sont fournis dans `data/` (séparateur `;`), avec la description des variables dans `data/student.txt`.

**Point d'attention :** 53 élèves ont `G3 = 0`. Ce ne sont pas de vraies notes mais des élèves qui ont abandonné en cours d'année. Tous ont **0 absence** enregistrée (ils n'étaient plus inscrits). On les garde comme « échec », mais cet artefact explique certaines règles qui paraissent étranges (voir §4.2).

## 3. Démarche et algorithmes

### 3.1 Profils d'élèves : K-means

- Variables : temps d'étude, échecs passés, absences (log), sorties, alcool semaine / week-end, temps libre, relations familiales, études des parents, projet d'études supérieures, internet.
- **Les notes ne sont pas utilisées** pour former les groupes : on regarde ensuite si les groupes ont des taux de réussite différents.
- Standardisation (`StandardScaler`) puis K-means (`n_init = 50`).
- Choix de k : méthode du coude + indice de silhouette, pour k de 2 à 10.
- Validation : comparaison avec une CAH (méthode de Ward) via l'indice de Rand ajusté, et projection ACP en 2D pour visualiser.

### 3.2 Règles d'association : Apriori (implémenté par nous)

- Chaque élève devient un « panier » d'items discrétisés, par exemple `Étude = < 2h`, `Sorties = fréquentes`, `Échecs passés = au moins 1`, plus son résultat `Résultat = Échec` ou `Résultat = Réussite`.
- **Apriori codé à la main** dans [`mining/apriori.py`](mining/apriori.py) : génération niveau par niveau, jointure des itemsets qui partagent un préfixe, élagage par anti-monotonie du support, comptage vectorisé sur une matrice booléenne.
- Génération des règles avec support, confiance, lift et conviction. On garde celles qui concluent sur le résultat, puis on retire les règles redondantes (une règle plus courte fait déjà aussi bien).
- Vérification : les tests comparent nos itemsets fréquents à ceux de `mlxtend`, résultat identique.

Paramètres par défaut : support ≥ 0,04 · confiance ≥ 0,40 · lift ≥ 1,2 · itemsets de 4 items maximum.

### 3.3 Prédiction de la note : régression linéaire multiple

Deux scénarios, pour savoir **quand** la prédiction devient fiable :

| Scénario | Variables | Usage |
|---|---|---|
| Rentrée | profil uniquement (21 variables) | repérage précoce |
| 2e trimestre | profil + G1 + G2 | confirmation |

Découpage 80 / 20 + validation croisée à 5 plis. Les coefficients sont standardisés pour pouvoir comparer le poids des variables.

## 4. Résultats

### 4.1 Quatre profils, des taux de réussite très différents

![Réussite par profil](reports/figures/reussite_par_profil.png)

| Profil | Élèves | Réussite | Moyenne G3 |
|---|---|---|---|
| G1 · Parents diplômés | 369 | **87 %** | 12,6 |
| G4 · Milieu modeste | 379 | 77 % | 11,0 |
| G2 · Fêtards, très sociables | 208 | 75 % | 10,9 |
| G3 · Sans projet d'études, déjà en difficulté | 88 | **49 %** | 8,4 |

Sans jamais voir une note, le K-means isole un groupe de 88 élèves dont un sur deux échoue. Silhouette = 0,13 : les groupes se chevauchent (normal pour des données de comportement), mais ils sont interprétables et utiles. L'accord avec la CAH (ARI = 0,26) confirme surtout le groupe à risque.

![Projection ACP](reports/figures/clusters_acp.png)

### 4.2 Les combinaisons qui mènent à l'échec

![Règles d'échec](reports/figures/regles_echec.png)

Apriori trouve 7 024 itemsets fréquents et retient 18 règles. Les plus fortes :

| Si l'élève… | Alors échec | Lift |
|---|---|---|
| a déjà échoué + sort souvent + a internet | 66 % | 3,0 |
| a déjà échoué + étudie moins de 2 h / semaine | 60 % | 2,7 |
| a déjà échoué + sort souvent | 61 % | 2,8 |
| ne vise pas d'études supérieures | 52 % | 2,4 |

Le taux d'échec moyen est de 22 % : ces profils ont **2,5 à 3 fois plus de risque**. L'échec passé est le facteur central, et il devient vraiment préoccupant quand il se combine avec peu de travail ou beaucoup de sorties.

La règle « absences rares + échec passé → échec » paraît contre-intuitive : elle vient des 53 élèves ayant abandonné, tous enregistrés avec 0 absence. C'est un bon exemple de règle statistiquement solide mais à interpréter avec le contexte.

### 4.3 La note se prédit mal à la rentrée, très bien au 2e trimestre

![Régression](reports/figures/regression_pred_reel.png)

| Scénario | R² test | R² CV 5 plis | MAE |
|---|---|---|---|
| Rentrée (profil seul) | 0,14 | 0,22 | 2,7 pts |
| 2e trimestre (+ G1, G2) | **0,81** | **0,83** | **1,0 pt** |

Le profil seul n'explique qu'environ 20 % de la variance : le comportement donne une tendance, pas une note. Dès que G1 et G2 sont connues, l'erreur moyenne tombe à 1 point. Les variables les plus influentes à la rentrée sont les échecs passés (−1,2 pt par écart-type), la matière (les maths sont plus difficiles) et le projet d'études supérieures.

**Conclusion :** à la rentrée, ce sont les profils (K-means) et les règles (Apriori) qui permettent de repérer les élèves à risque ; la régression prend le relais dès les premières notes.

## 5. Installation

Prérequis : Python 3.10 ou plus récent.

```bash
git clone <url-du-depot>
cd edumine

python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

Dépendances principales : `pandas`, `numpy`, `scikit-learn`, `mlxtend` (uniquement pour vérifier notre Apriori), `streamlit`, `plotly`, `matplotlib`, `pytest`.

## 6. Utilisation

### Lancer l'application web

```bash
streamlit run app.py
```

L'application s'ouvre sur http://localhost:8501. Elle contient cinq onglets :

| Onglet | Contenu |
|---|---|
| Vue d'ensemble | indicateurs, distribution des notes, taux de réussite selon une variable au choix |
| Profils (K-means) | projection ACP, réussite par profil, carte des profils moyens, choix de k |
| Règles (Apriori) | tableau des règles filtrable, nuage support / confiance, export CSV |
| Prédiction (Régression) | comparaison des deux scénarios, prédit vs réel, coefficients |
| Simulateur | saisie d'un élève → verdict, note estimée, profil, règles applicables |

La barre latérale permet de filtrer par matière et de modifier k ainsi que les seuils d'Apriori : tout est recalculé en direct.

### Reproduire l'expérimentation

```bash
python scripts/run_analysis.py
```

Génère les graphiques dans `reports/figures/`, les chiffres clés dans `reports/results.json` et les règles dans `reports/rules.csv`.

### Lancer les tests

```bash
pytest
```

Vérifie Apriori sur un petit exemple de panier, puis compare nos itemsets fréquents à ceux de `mlxtend` sur le jeu complet.

### Captures d'écran

| Vue d'ensemble | Profils |
|---|---|
| ![](docs/screenshots/1_vue_ensemble.png) | ![](docs/screenshots/2_profils.png) |
| **Règles** | **Régression** |
| ![](docs/screenshots/3_regles.png) | ![](docs/screenshots/4_regression.png) |

## 7. Structure du dépôt

```
edumine/
├── app.py                  application Streamlit
├── mining/
│   ├── data.py             chargement et préparation des données
│   ├── items.py            discrétisation : élève → panier d'items
│   ├── apriori.py          Apriori + génération des règles (implémentation maison)
│   ├── clustering.py       K-means, CAH, ACP, nommage des profils
│   └── regression.py       régression linéaire, deux scénarios
├── scripts/
│   └── run_analysis.py     expérimentation complète → reports/
├── tests/
│   └── test_apriori.py
├── data/                   jeu de données UCI
├── reports/                figures et résultats générés
├── docs/screenshots/       captures de l'application
├── presentation/           support de soutenance (.pptx)
└── requirements.txt
```

## 8. Limites et pistes

- **Données anciennes et locales** (Portugal, 2005-2006) : les profils ne se transposent pas tels quels à un autre système scolaire.
- **Corrélation ≠ causalité** : une règle dit que des facteurs apparaissent ensemble, pas que l'un cause l'autre.
- **Abandons codés G3 = 0** : on pourrait les traiter comme une classe à part.
- **Silhouette faible** : un clustering sur des variables ordinales gagnerait à être testé avec K-prototypes ou une distance adaptée.
- Pistes : classification directe Réussite / Échec (arbre de décision, comparaison avec les règles), application aux données d'un établissement local.

## Référence

P. Cortez and A. Silva. *Using Data Mining to Predict Secondary School Student Performance.* Proceedings of 5th FUture BUsiness TEChnology Conference, 2008. Données : https://archive.ics.uci.edu/dataset/320/student+performance
