# data-mining-adult-income
Mini-projet Data Mining : prédiction du revenu annuel (Adult Income) par classification supervisée
# Mini-projet : Prédiction du revenu des adultes avec les techniques de Data Mining

## 1. Introduction générale

Le Data Mining est un domaine qui consiste à extraire des connaissances et des informations utiles à partir de grandes quantités de données. Il permet d'identifier des tendances, de découvrir des relations entre différentes variables et de construire des modèles capables de réaliser des prédictions.

Dans le cadre de ce mini-projet, nous avons choisi d'étudier un problème de classification visant à prédire la catégorie de revenu d'un individu à partir de ses caractéristiques personnelles, sociales et professionnelles.

Ce travail nous permet de mettre en pratique les différentes étapes d'un projet de Data Mining, depuis l'exploration et le prétraitement des données jusqu'à l'application et l'évaluation de plusieurs algorithmes de Machine Learning.

## 2. Présentation et compréhension du problème

### 2.1. Problématique

La problématique principale de ce projet consiste à déterminer si le revenu annuel d'un individu est inférieur ou égal à 50 000 dollars ou supérieur à 50 000 dollars, en utilisant les informations disponibles sur cet individu.

Il s'agit donc d'un problème de classification binaire, puisque la variable à prédire possède deux classes possibles.

### 2.2. Objectifs du projet

Les objectifs principaux de ce travail sont :

- Comprendre et explorer un jeu de données réel.
- Identifier les caractéristiques qui peuvent être liées au revenu.
- Nettoyer et préparer les données avant leur utilisation.
- Appliquer différents algorithmes de classification.
- Évaluer les performances des modèles obtenus.
- Analyser les résultats afin de comprendre les avantages et les limites de chaque approche.

## 3. Présentation du jeu de données

### 3.1. Source des données

Pour réaliser ce projet, nous avons utilisé le jeu de données **Adult Income Dataset**, également appelé Census Income Dataset. Il est disponible sur le dépôt UCI Machine Learning Repository.

Ce jeu de données contient des informations issues du recensement américain et permet d'étudier les relations entre les caractéristiques des individus et leur catégorie de revenu.

### 3.2. Description des données

Le jeu de données contient initialement :

- 32 561 observations.
- 15 variables au total.
- 14 variables explicatives.
- Une variable cible appelée `income`.

Les variables explicatives décrivent plusieurs aspects de la vie des individus, notamment :

- **Âge (`age`)** : âge de l'individu.
- **Niveau d'études (`education`)** : niveau scolaire atteint.
- **Profession (`occupation`)** : activité professionnelle.
- **État matrimonial (`marital-status`)** : situation familiale.
- **Sexe (`sex`)** : sexe de l'individu.
- **Heures travaillées (`hours-per-week`)** : nombre d'heures travaillées par semaine.
- **Pays d'origine (`native-country`)** : pays d'origine de l'individu.

### 3.3. Variable cible

La variable cible est `income`. Elle représente la catégorie de revenu de chaque individu et possède deux valeurs :

- `<=50K` : revenu inférieur ou égal à 50 000 dollars.
- `>50K` : revenu supérieur à 50 000 dollars.

L'objectif des modèles est donc d'apprendre à partir des variables explicatives afin de prédire correctement cette catégorie.

## 4. Analyse exploratoire des données (EDA)

### 4.1. Objectif de l'analyse exploratoire

L'analyse exploratoire des données (Exploratory Data Analysis) constitue la première étape de notre travail. Elle permet de comprendre la structure du jeu de données, d'identifier les éventuels problèmes de qualité et de découvrir les principales caractéristiques des observations.

Cette étape facilite également le choix des méthodes de prétraitement et permet d'obtenir une première compréhension des relations entre les variables.

### 4.2. Analyse de la structure des données

Nous avons commencé par examiner la dimension du jeu de données, les noms des colonnes et les types des variables. Cette analyse permet de distinguer les variables numériques des variables catégorielles et de comprendre les informations disponibles.

### 4.3. Détection des valeurs manquantes

L'analyse a révélé la présence de valeurs manquantes dans certaines variables, principalement :

- `workclass`
- `occupation`
- `native-country`

Ces valeurs doivent être traitées avant l'entraînement des modèles afin d'éviter les erreurs et de préserver la qualité des données.

### 4.4. Détection des doublons

Nous avons également recherché les observations dupliquées. Cette étape est importante, car les doublons peuvent influencer les résultats de l'analyse et donner un poids excessif à certaines observations.

L'analyse initiale a permis d'identifier 24 lignes dupliquées.

### 4.5. Analyse de la distribution de la variable cible

L'étude de la variable `income` montre que les deux catégories ne sont pas représentées dans les mêmes proportions. La majorité des individus appartient à la classe `<=50K`, tandis que la classe `>50K` est moins représentée.

Ce déséquilibre est important à prendre en considération pendant l'apprentissage et l'évaluation des modèles.

### 4.6. Analyse des relations entre les variables

Nous avons étudié les relations entre plusieurs caractéristiques et la catégorie de revenu à l'aide de statistiques descriptives et de visualisations graphiques.

Les principales observations sont les suivantes :

- **Âge :** la majorité des individus appartient aux tranches d'âge intermédiaires.
- **Heures travaillées :** une concentration importante est observée autour de 40 heures par semaine.
- **Niveau d'études :** les individus ayant un niveau d'études plus élevé présentent généralement une proportion plus importante de revenus supérieurs à 50 000 dollars.
- **État matrimonial :** la distribution des revenus varie selon la situation matrimoniale.
- **Sexe :** les proportions des deux catégories de revenu présentent des différences selon le sexe.

Ces observations permettent de mieux comprendre les données et de mettre en évidence des tendances intéressantes avant la construction des modèles.

## 5. Prétraitement des données (Data Preprocessing)

Le prétraitement constitue une étape essentielle du projet. Son objectif est de transformer les données brutes en un format adapté aux algorithmes de Machine Learning.

### 5.1. Nettoyage des données

Nous avons effectué plusieurs opérations de nettoyage :

- Suppression des lignes dupliquées.
- Suppression des espaces inutiles dans les valeurs textuelles.
- Harmonisation des valeurs de la variable cible.
- Vérification de la cohérence des données.

Ces opérations permettent de réduire les incohérences et d'améliorer la qualité du jeu de données.

### 5.2. Gestion des valeurs manquantes

Pour traiter les valeurs manquantes, nous avons utilisé deux méthodes différentes selon le type de variable :

- **Variables numériques :** remplacement par la médiane.
- **Variables catégorielles :** remplacement par la valeur la plus fréquente.

La médiane est moins sensible aux valeurs extrêmes que la moyenne, tandis que la valeur la plus fréquente permet de remplacer les données catégorielles manquantes par une catégorie représentative.

### 5.3. Encodage des variables catégorielles

Les algorithmes de Machine Learning nécessitent généralement des données numériques. Nous avons donc utilisé la méthode `OneHotEncoder` pour transformer les variables catégorielles en représentations numériques.

Cette technique crée des colonnes binaires correspondant aux différentes catégories d'une variable, ce qui permet de rendre ces informations exploitables par les modèles.

### 5.4. Standardisation des variables numériques

Nous avons utilisé `StandardScaler` pour standardiser les variables numériques.

Cette méthode transforme les données afin de leur donner une moyenne proche de zéro et un écart-type proche de un. Elle permet notamment d'éviter que les différences d'échelle entre les variables influencent excessivement certains algorithmes, comme la régression logistique.

### 5.5. Division des données (Train/Test Split)

Après le prétraitement, les données ont été divisées en deux ensembles :

- **Ensemble d'entraînement : 80 %** des données.
- **Ensemble de test : 20 %** des données.

L'ensemble d'entraînement est utilisé pour construire les modèles, tandis que l'ensemble de test permet d'évaluer leur capacité à effectuer des prédictions sur des observations inconnues.

Nous avons utilisé `random_state=42` pour garantir la reproductibilité des résultats et `stratify=y` pour conserver la proportion des classes dans les deux ensembles.

## 6. Application des algorithmes de Machine Learning

Après avoir préparé les données, nous avons appliqué trois algorithmes de classification afin de prédire la catégorie de revenu des individus.

### 6.1. Arbre de décision (Decision Tree)

L'arbre de décision est un algorithme de classification qui fonctionne à partir d'une succession de règles organisées sous forme d'arbre.

Il divise progressivement les observations en fonction des caractéristiques les plus pertinentes jusqu'à atteindre une décision finale.

Dans notre projet, le modèle analyse les caractéristiques des individus, comme l'âge, le niveau d'études et la profession, afin de déterminer leur catégorie de revenu.

**Avantages :**
- Facile à comprendre et à interpréter.
- Peut gérer des relations non linéaires.
- Permet d'identifier les caractéristiques importantes pour la classification.

**Limites :**
- Peut être sensible aux variations des données.
- Risque de surapprentissage si l'arbre devient trop complexe.

### 6.2. Régression logistique (Logistic Regression)

La régression logistique est un algorithme de classification qui estime la probabilité qu'une observation appartienne à une classe donnée.

Dans notre cas, elle permet d'estimer la probabilité qu'un individu appartienne à la catégorie `>50K` ou `<=50K`.

Le modèle utilise une combinaison des variables explicatives pour calculer une probabilité, puis attribue une classe en fonction d'un seuil de décision.

Nous avons utilisé `class_weight="balanced"` afin de prendre en considération le déséquilibre entre les deux catégories de revenu.

**Avantages :**
- Simple et rapide à entraîner.
- Fournit des probabilités de classification.
- Permet d'interpréter les coefficients associés aux variables.

**Limites :**
- Peut être moins performant lorsque les relations entre les variables et la cible sont fortement non linéaires.
- Ses performances dépendent de la qualité du prétraitement et de la représentation des données.

### 6.3. Gradient Boosting

Le Gradient Boosting est une méthode d'ensemble qui combine plusieurs modèles faibles, généralement des arbres de décision, pour construire un modèle plus performant.

Contrairement à une méthode qui construit un seul arbre, le Gradient Boosting entraîne les arbres successivement. Chaque nouvel arbre cherche à corriger les erreurs commises par les modèles précédents.

Dans notre projet, cette méthode permet d'exploiter les différentes caractéristiques des individus afin d'améliorer la prédiction de leur catégorie de revenu.

**Avantages :**
- Peut capturer des relations complexes entre les variables.
- Combine plusieurs modèles pour améliorer les prédictions.
- Permet d'obtenir une mesure de l'importance des caractéristiques.

**Limites :**
- Peut nécessiter davantage de temps d'entraînement.
- Le choix des paramètres influence fortement les performances.
- Peut être sujet au surapprentissage si les paramètres ne sont pas adaptés.

## 7. Évaluation des modèles

Après l'entraînement, nous avons évalué les modèles à l'aide de plusieurs métriques afin de mesurer leur qualité de prédiction.

### 7.1. Accuracy (Exactitude)

L'Accuracy représente la proportion de prédictions correctes parmi l'ensemble des prédictions réalisées. Elle donne une première indication sur la performance globale du modèle.

Cependant, dans notre projet, les classes sont déséquilibrées. Une bonne Accuracy ne signifie donc pas nécessairement que le modèle détecte correctement les deux catégories de revenu.

### 7.2. Precision (Précision)

La Precision mesure la proportion des individus prédits comme appartenant à la classe positive qui appartiennent réellement à cette classe.

Elle permet notamment d'évaluer le nombre de fausses prédictions positives.

### 7.3. Recall (Rappel)

Le Recall mesure la proportion des individus appartenant réellement à la classe positive qui ont été correctement identifiés par le modèle.

Cette métrique est importante lorsque l'on souhaite éviter de manquer les individus appartenant à la catégorie de revenu supérieure à 50 000 dollars.

### 7.4. F1-score

Le F1-score représente la moyenne harmonique entre la Precision et le Recall. Il permet d'évaluer simultanément ces deux métriques et constitue un indicateur intéressant lorsque les classes sont déséquilibrées.

### 7.5. Matrice de confusion (Confusion Matrix)

La matrice de confusion permet d'analyser les prédictions du modèle en distinguant quatre catégories :

- **True Positive (TP) :** observations positives correctement prédites.
- **True Negative (TN) :** observations négatives correctement prédites.
- **False Positive (FP) :** observations négatives prédites comme positives.
- **False Negative (FN) :** observations positives prédites comme négatives.

Elle permet de mieux comprendre les erreurs commises par chaque modèle.

### 7.6. ROC-AUC

La courbe ROC représente la capacité du modèle à distinguer les deux classes pour différents seuils de décision.

La valeur AUC correspond à l'aire sous cette courbe. Plus cette valeur est proche de 1, meilleure est généralement la capacité de discrimination du modèle.

## 8. Analyse et interprétation des résultats

L'application des trois algorithmes permet d'étudier différentes approches pour résoudre le même problème de classification.

L'Arbre de décision offre une représentation facilement interprétable des règles de classification. La Régression logistique permet d'estimer les probabilités d'appartenance aux catégories de revenu, tandis que le Gradient Boosting combine plusieurs arbres afin de corriger progressivement les erreurs de prédiction.

L'analyse des métriques permet de comprendre le comportement de chaque modèle, notamment sa capacité à reconnaître la classe majoritaire et la classe minoritaire.

La comparaison doit prendre en considération plusieurs indicateurs, et pas uniquement l'Accuracy. Le F1-score, le Recall et le ROC-AUC sont particulièrement utiles pour compléter l'analyse dans le contexte de notre jeu de données déséquilibré.

Les résultats numériques obtenus lors des expérimentations permettent finalement d'identifier le modèle le plus adapté à notre problème.

## 9. Outils et technologies utilisés

Pour réaliser ce projet, nous avons utilisé plusieurs outils et bibliothèques :

- **Python :** langage de programmation utilisé pour le développement.
- **Pandas :** manipulation et analyse des données.
- **NumPy :** opérations numériques et calculs.
- **Matplotlib :** création de graphiques et visualisations.
- **Seaborn :** visualisation statistique des données.
- **Scikit-learn :** prétraitement, entraînement et évaluation des modèles.
- **Google Colab :** environnement de développement et d'exécution des notebooks.
- **Git et GitHub :** gestion des versions et partage du projet.

## 10. Conclusion générale

Ce mini-projet nous a permis de mettre en pratique les principales étapes d'un processus de Data Mining appliqué à un problème réel de classification.

Nous avons commencé par explorer et comprendre le jeu de données Adult Income, puis nous avons effectué les opérations nécessaires de nettoyage et de prétraitement. Ensuite, nous avons appliqué trois algorithmes de classification : Decision Tree, Logistic Regression et Gradient Boosting.

L'évaluation des modèles à travers plusieurs métriques nous a permis d'étudier leurs performances et de mieux comprendre leurs comportements face au déséquilibre des classes.

Ce travail nous a également permis de comprendre l'importance de la qualité des données, du choix des méthodes de prétraitement et de l'utilisation de métriques adaptées pour construire et évaluer des modèles de Machine Learning.

En définitive, ce projet représente une application pratique des concepts de Data Mining et constitue une expérience enrichissante dans la manipulation des données, la modélisation prédictive et l'interprétation des résultats.
