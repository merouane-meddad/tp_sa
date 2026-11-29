# Présentation par slides

## Slide 1 — Analyse de sentiment de tweets

**À dire**

Bonjour à toutes et à tous. Aujourd'hui, nous présentons un projet d'analyse de sentiment sur des
tweets. L'objectif est de prédire si un tweet est négatif, neutre ou positif.

Notre travail comprend trois parties : l'analyse descriptive du corpus, la comparaison de plusieurs
modèles de classification et l'étude de l'apport des métadonnées.

**Pas de graphique sur cette slide**

---

## Slide 2 — Description du jeu de données

**À dire**

Le jeu d'entraînement contient 50 306 tweets collectés principalement entre 2011 et décembre
2015. Le jeu de test contient 12 284 tweets publiés en novembre et décembre 2016.

Les classes sont négatif pour -1, neutre pour 0 et positif pour 1. Le corpus est réel, bruité et
temporellement décalé : le vocabulaire et les sujets changent entre les deux périodes.

**Pas de graphique sur cette slide**

---

## Slide 3 — Distribution des classes

**À dire**

Dans l'entraînement, 44,9 % des tweets sont neutres, 39,6 % positifs et 15,6 % négatifs.
Dans le test, la distribution change : 32,3 % sont négatifs, 48,3 % neutres et 19,3 % positifs.

Le test contient donc deux fois plus de tweets négatifs et deux fois moins de positifs que
l'entraînement. Nous utilisons donc le macro-F1, le macro-rappel et le F1-PN plutôt que
l'accuracy seule.

**Graphique**

![Distribution des classes](reports/figures/task1_class_distribution.png)

**Message à faire ressortir :** Le décalage de distribution est important pour l'évaluation finale.

---

## Slide 4 — Qualité et préparation des données

**À dire**

Le corpus contenait plusieurs sources de bruit. Nous avons détecté 686 lignes dupliquées,
87 textes associés à des étiquettes contradictoires et des artefacts d'encodage dans environ
37 % des textes bruts.

Nous avons réparé les caractères mal décodés, retiré les conflits d'étiquettes et conservé une seule
copie des doublons. Le modèle utilise finalement 49 421 tweets d'entraînement.

**Pas de graphique sur cette slide**

---

## Slide 5 — Longueur des tweets

**À dire**

Les tweets négatifs ont une médiane d'environ 127 caractères, contre 125 pour les neutres et
121 pour les positifs. Les distributions se chevauchent fortement.

Malgré un test statistique significatif, l'effet pratique est faible : la classe explique moins
de 1 % de la variation de la longueur. La longueur seule n'est donc pas un bon attribut
discriminant.

**Graphique**

![Distribution des longueurs](reports/figures/task1_lengths.png)

**Message à faire ressortir :** Les différences de longueur sont trop petites pour être utilisées
comme séparateur principal.

---

## Slide 6 — Mots fréquents et polarité

**À dire**

Les mots fréquents décrivent surtout les sujets de collecte : dates, événements sportifs,
concerts, élections ou sorties de films.

Les négations sont particulièrement utiles. *Not*, *no* et *don't* sont deux à trois fois plus
fréquentes dans les tweets négatifs. Il faut donc conserver certaines négations dans le
prétraitement.

Le Delta TF-IDF met en évidence les termes positifs comme *excellent*, *amazing* et *lovely*, ainsi
que les termes négatifs comme *horrible*, *worst*, *terror* ou *prison*.

**Graphique**

![Termes polarisés](reports/figures/task1_polar_terms.png)

**Message à faire ressortir :** Une partie du signal vient du vocabulaire d'opinion, mais aussi des
sujets temporels du corpus.

---

## Slide 7 — Marqueurs visibles

**À dire**

Les marqueurs visibles apportent aussi des informations. Le point d'exclamation apparaît dans
33,1 % des tweets positifs, contre environ 12,5 % des neutres et 12,8 % des négatifs.

Les URLs sont surtout présentes dans les tweets neutres, tandis que les émoticônes positives sont
plus fréquentes dans les tweets positifs. Les emoji sont absents de l'entraînement mais présents
dans le test.

**Graphique**

![Marqueurs visibles](reports/figures/task1_marker_rates.png)

**Message à faire ressortir :** Les marqueurs ponctuent la polarité, mais ils représentent un signal
plus faible que le vocabulaire.

---

## Slide 8 — Prétraitement testé

**À dire**

Nous avons comparé plusieurs prétraitements pour les modèles classiques : nettoyage seul,
suppression des mots vides, lemmatisation, racinisation, puis lemmatisation avec conservation des
mots vides.

La meilleure configuration conserve les mots vides et applique la lemmatisation. Elle atteint
0,643 de macro-F1 en validation croisée.

Retirer les mots vides réduit le vocabulaire d'un tiers, mais n'améliore pas les résultats.

**Pas de graphique dédié sur cette slide**

---

## Slide 9 — Pipeline des modèles testés

**À dire**

Nous avons suivi un pipeline commun pour toutes les familles de modèles testées.

Le corpus est d'abord nettoyé, dédupliqué et séparé en 90 % pour l'entraînement et 10 % pour la
validation, avec une stratification des classes.

Pour les méthodes classiques, nous avons testé cinq représentations ou familles : TF-IDF,
Delta TF-IDF, word2vec pondéré par Delta TF-IDF, puis des classificateurs Naive Bayes,
SVM linéaire, régression logistique et MLP. Nous avons aussi ajouté un vote majoritaire entre
Naive Bayes, SVM et régression logistique.

Pour les réseaux neuronaux, nous avons testé un RNN simple, un LSTM et un CNN+LSTM, tous
initialisés par des embeddings word2vec entraînés sur les tweets.

Pour les modèles classiques, les hyperparamètres sont sélectionnés par recherche sur grille avec
validation croisée à cinq plis sur le train. Les réseaux utilisent une validation pour l'arrêt
précoce. Dans tous les cas, le jeu de test est conservé jusqu'à la comparaison finale.

**Graphique**

![Pipeline des modèles testés](reports/figures/task2_model_pipeline.svg)

**Message à faire ressortir :** Toutes les possibilités sont comparées sur le même train,
la même validation et les mêmes métriques.

---

## Slide 10 — Résultats des modèles classiques

**À dire**

Le meilleur modèle classique est le SVM linéaire avec Delta TF-IDF. Il atteint 0,658 de macro-F1
en validation et 0,617 sur le test.

Le TF-IDF classique atteint 0,606 sur le test. Delta TF-IDF apporte donc environ 1,1 point
d'amélioration.

**Graphique**

![Comparaison des modèles classiques](reports/figures/task2_classical_comparison.png)

**Message à faire ressortir :** Une représentation discriminante bien choisie peut battre plusieurs
architectures plus complexes.

---

## Slide 11 — Résultats de tous les modèles

**À dire**

Nous avons également testé un MLP, un RNN simple, un LSTM, un CNN+LSTM, du word2vec pondéré,
Naive Bayes, une régression logistique et un vote majoritaire.

Le SVM Delta TF-IDF reste le meilleur modèle en macro-F1. Le CNN+LSTM atteint 0,613 de macro-F1
sur le test et obtient le meilleur macro-rappel avec 0,622.

Le LSTM obtient 0,609 de macro-F1 et 0,620 de macro-rappel.

**Graphique**

![Comparaison de tous les modèles](reports/figures/task2_all_models_comparison.png)

**Message à faire ressortir :** Les modèles récurrents sont meilleurs pour détecter les négatifs,
mais le SVM reste meilleur globalement sur le macro-F1.

---

## Slide 12 — Pourquoi les modèles récurrents sont intéressants

**À dire**

La progression RNN → LSTM → CNN+LSTM illustre les concepts vus en cours.

Le RNN simple conserve moins bien l'information sur de longues séquences. Le LSTM utilise des portes
pour mémoriser ou oublier les informations pertinentes. Le CNN+LSTM ajoute une extraction locale
des motifs avant la modélisation séquentielle.

Les modèles récurrents rappellent mieux les tweets négatifs : ils dépassent 0,71 de rappel négatif,
contre environ 0,57 à 0,64 pour les modèles linéaires.

**Pas de graphique obligatoire sur cette slide**

---

## Slide 13 — Erreurs de classification

**À dire**

La difficulté principale est la confusion entre les tweets neutres et les tweets polarisés.
Les confusions directement négatif ↔ positif sont moins fréquentes.

Tous les modèles perdent environ quatre points entre validation et test. Ce résultat est surtout
lié au décalage temporel et thématique entre 2011–2015 et 2016.

**Graphiques**

![Matrices de confusion classiques](reports/figures/task2_classical_confusions.png)

![Matrices de confusion des réseaux](reports/figures/task2_neural_confusions.png)

**Message à faire ressortir :** Les erreurs montrent que le modèle confond surtout l'absence
d'opinion avec une opinion faible.

---

## Slide 14 — Métadonnées étudiées

**À dire**

Nous avons ajouté au texte plusieurs métadonnées : URLs, émoticônes, emoji, ponctuation, emphase,
marqueurs d'ironie et injures censurées.

Le point d'exclamation est présent dans 33,1 % des positifs. Les jurons non censurés apparaissent
dans 13,4 % des négatifs. Les URLs sont plus fréquentes dans les neutres.

**Graphique**

![Présence des métadonnées](reports/figures/task3_metadata_presence.png)

**Message à faire ressortir :** Chaque métadonnée donne un signal, mais aucune n'est aussi
discriminante que le texte lui-même.

---

## Slide 15 — Apport des métadonnées au classificateur

**À dire**

Le texte seul atteint 0,654 de macro-F1 en validation. En ajoutant toutes les métadonnées, le
score atteint 0,663 : le gain est donc d'environ un point.

Ce gain vient presque entièrement de la ponctuation. Les émoticônes n'apportent pas beaucoup
car elles sont déjà remplacées par des jetons comme EMOPOS ou EMONEG dans le texte.

Les métadonnées seules obtiennent seulement 0,451 de macro-F1.

**Pas de graphique dédié sur cette slide**

---

## Slide 16 — Limites du projet

**À dire**

Plusieurs limites doivent être mentionnées.

Les mots polarisés peuvent refléter les sujets de collecte plutôt que l'opinion elle-même.
Le décalage entre les périodes introduit des changements de vocabulaire, de sujets et de
distribution.

Les embeddings récurrents sont entraînés sur un corpus limité. Les détecteurs d'ironie sont fondés
sur des règles et restent peu fiables. Enfin, certains emoji ont plusieurs sens selon le contexte.

**Pas de graphique sur cette slide**

---

## Slide 17 — Conclusion

**À dire**

Pour conclure, le meilleur modèle global est le SVM linéaire avec Delta TF-IDF, avec 0,617 de
macro-F1 sur le test.

Le CNN+LSTM constitue une alternative intéressante si l'application cherche surtout à détecter
les tweets négatifs, puisqu'il obtient le meilleur macro-rappel.

Les métadonnées améliorent légèrement le score, mais le texte reste la principale source
d'information.

Les améliorations possibles sont l'utilisation d'embeddings pré-entraînés sur de grands corpus
Twitter, un modèle comme BERTweet, une meilleure représentation des emoji et un détecteur d'ironie
appris à partir de données annotées.

**Pas de graphique sur cette slide**

Merci pour votre attention.
