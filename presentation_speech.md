# Discours de présentation — Analyse de sentiment de tweets

## Introduction

Bonjour à toutes et à tous.

Aujourd'hui, nous présentons un projet d'analyse de sentiment appliqué à des tweets. Notre
objectif est de prédire automatiquement si un tweet est **négatif, neutre ou positif**.

Le projet est organisé autour de trois parties :

1. une analyse descriptive du corpus ;
2. la comparaison de plusieurs méthodes de classification ;
3. une étude de l'apport des métadonnées, comme les URLs, la ponctuation ou les émoticônes.

Nous expliquerons d'abord les caractéristiques des données, puis les résultats obtenus, avant de
conclure sur les forces, les limites et les perspectives du travail.

## Première partie : analyse du corpus

Notre jeu d'entraînement contient 50 306 tweets collectés principalement entre 2011 et
décembre 2015. Le jeu de test contient 12 284 tweets publiés en novembre et décembre 2016.

Cette différence est importante : les données ne viennent pas exactement du même contexte
temporel. Le vocabulaire, les sujets et les priors de classes peuvent donc changer entre
l'entraînement et le test.

Avant l'analyse, nous avons dû corriger plusieurs problèmes de qualité. Le chargeur répare des
artefacts d'encodage présents dans environ 37 % des textes bruts : échappements JSON, entités
HTML, guillemets CSV ou caractères mal décodés.

Nous avons aussi identifié 686 lignes exactement dupliquées et 87 textes associés à des
étiquettes contradictoires. Pour éviter que ces erreurs influencent l'apprentissage, les conflits
sont retirés et les doublons sont réduits à une occurrence. Finalement, 49 421 tweets sont
conservés pour la modélisation.

Le corpus est déséquilibré. Dans l'entraînement, 44,9 % des tweets sont neutres, 39,6 % sont
positifs et seulement 15,6 % sont négatifs. Dans le test, la distribution change nettement :
32,3 % sont négatifs, 48,3 % neutres et seulement 19,3 % positifs.

Le test contient donc deux fois plus de tweets négatifs et deux fois moins de tweets positifs que
l'entraînement.

![Distribution des classes](reports/figures/task1_class_distribution.png)

Sur cette figure, on voit clairement le décalage de distribution. C'est pourquoi l'accuracy seule
n'est pas suffisante : elle pourrait masquer de mauvaises prédictions sur les classes minoritaires.
Nous avons donc privilégié le macro-F1, le macro-rappel et le F1-PN.

### Longueur des tweets

Les tweets négatifs ont une médiane d'environ 127 caractères, contre 125 pour les neutres et 121
pour les positifs. Les longueurs sont donc assez proches.

![Distribution des longueurs](reports/figures/task1_lengths.png)

Bien que le test statistique soit significatif à cause de la grande taille du corpus, l'effet est
pratiquement très faible : la classe explique moins de 1 % de la variation de la longueur.
Ainsi, la longueur seule n'est pas un attribut discriminant.

### Vocabulaire et polarité

Les mots les plus fréquents sont souvent liés aux sujets ayant servi à collecter les données :
événements sportifs, sorties de films, concerts, élections ou dates. Cette observation rappelle
que les mots fréquents ne représentent pas toujours une opinion.

En revanche, les négations sont importantes. Les termes *not*, *no* et *don't* sont deux à trois
fois plus fréquents dans les tweets négatifs. Il ne faut donc pas supprimer systématiquement les
mots vides : certains peuvent être très informatifs.

Le Delta TF-IDF permet d'aller plus loin que les fréquences simples. Il met en évidence des
termes positifs comme *excellent*, *amazing*, *lovely* ou *congrats*. Du côté négatif, on trouve
à la fois des termes évaluatifs, comme *horrible* ou *worst*, et des mots liés à des événements
violents ou judiciaires, comme *terror*, *prison* ou *manslaughter*.

![Termes polarisés](reports/figures/task1_polar_terms.png)

Cette figure montre que le modèle peut apprendre à la fois des opinions et des sujets historiques.
Cette seconde source peut réduire la généralisation vers un autre corpus ou vers une autre période.

### Marqueurs visibles

Enfin, certains marqueurs sont associés à la polarité. Les points d'exclamation apparaissent dans
33,1 % des tweets positifs, contre environ 12,5 % des tweets neutres ou négatifs.

Les URLs sont surtout présentes dans les tweets neutres, avec une fréquence d'environ 32,8 %. Elles
correspondent souvent à des titres d'articles ou à des liens partagés.

![Marqueurs visibles](reports/figures/task1_marker_rates.png)

Les émoticônes ASCII positives sont rares, mais elles restent clairement associées aux sentiments
positifs. Dans le même temps, les emoji sont absents de l'entraînement et présents dans le test.
Cette différence constitue une difficulté supplémentaire lors du transfert.

## Deuxième partie : comparaison des modèles

Nous avons ensuite comparé les méthodes classiques de la partie analyse des sentiments et plusieurs
architectures neuronales.

Pour le prétraitement, nous avons testé le nettoyage, le retrait des mots vides, la
lemmatisation, la racinisation et une configuration conservant les mots vides avec
lemmatisation.

La meilleure configuration pour la régression logistique conserve les mots vides et applique la
lemmatisation. Elle atteint 0,643 de macro-F1 en validation croisée.

La suppression des mots vides réduit le vocabulaire d'un tiers, mais n'améliore pas les résultats.
Sur des tweets courts, des mots comme *but*, *so* ou *too* peuvent porter de l'information
importante.

Nous avons ensuite appliqué un pipeline de comparaison unique à toutes les possibilités.
Après nettoyage et déduplication, les données sont séparées en entraînement 90 % et validation
10 %, avec stratification des classes. Pour les modèles classiques, les hyperparamètres sont
sélectionnés par validation croisée à cinq plis ; les réseaux utilisent la validation pour l'arrêt
précoce. Le test n'est utilisé qu'à la fin.

Les modèles classiques combinent TF-IDF, Delta TF-IDF ou word2vec pondéré avec Naive Bayes,
SVM linéaire, régression logistique ou MLP, ainsi qu'un vote majoritaire. Les réseaux comparent
un RNN simple, un LSTM et un CNN+LSTM initialisés avec des embeddings word2vec.

Nous avons donc testé dix familles de modèles dans ce cadre commun.

![Comparaison des modèles classiques](reports/figures/task2_classical_comparison.png)

Le meilleur résultat revient au **SVM linéaire avec Delta TF-IDF**. Il atteint :

- 0,658 de macro-F1 en validation ;
- 0,617 de macro-F1 en test ;
- 0,614 de macro-rappel en test.

Le TF-IDF classique atteint 0,606 de macro-F1 sur le test : le SVM Delta TF-IDF gagne donc
environ 1,1 point.

![Comparaison de tous les modèles](reports/figures/task2_all_models_comparison.png)

Cette figure montre que les principaux modèles obtenus restent proches. Le LSTM atteint 0,609 de
macro-F1 sur le test, tandis que le CNN+LSTM atteint 0,613. Ces deux modèles obtiennent les
meilleurs rappels globaux, avec 0,620 pour le LSTM et 0,622 pour le CNN+LSTM.

Plusieurs conclusions ressortent.

Premièrement, **Delta TF-IDF est la meilleure représentation pour ce corpus**. Il pondère les
n-grammes selon leur capacité à distinguer les classes.

Deuxièmement, les réseaux récurrents améliorent surtout le rappel des classes minoritaires. Les
modèles linéaires obtiennent un rappel négatif compris approximativement entre 0,57 et 0,64,
tandis que le LSTM et le CNN+LSTM dépassent 0,71.

Troisièmement, la progression RNN → LSTM → CNN+LSTM est cohérente avec les concepts du cours. Le
RNN simple reste en dessous des autres architectures, notamment à cause de la difficulté à
conserver l'information sur de longues séquences. Le LSTM réduit ce problème grâce à ses portes
de mémoire. Enfin, la convolution du CNN+LSTM permet d'extraire des motifs locaux avant la
modélisation séquentielle.

Quatrièmement, le vote majoritaire entre Naive Bayes, SVM et régression logistique n'améliore pas
les résultats. Ces modèles utilisent des attributs similaires et produisent souvent les mêmes
erreurs.

Cinquièmement, le MLP surapprend avec près de 30 000 n-grammes. Même avec arrêt précoce, il reste
derrière les modèles linéaires.

Enfin, tous les modèles perdent environ quatre points entre validation et test. Cela n'est pas dû
à un seul modèle : c'est surtout la conséquence du décalage temporel et thématique entre les deux
périodes.

Les matrices de confusion montrent que la difficulté principale n'est pas la séparation négatif-
positif, mais la confusion entre les tweets neutres et les tweets polarisés.

![Matrices de confusion classiques](reports/figures/task2_classical_confusions.png)

Les modèles classiques confondent surtout les exemples neutres avec les classes négatives ou
positives.

![Matrices de confusion des réseaux](reports/figures/task2_neural_confusions.png)

Les réseaux récurrents rappellent mieux les tweets négatifs, mais peuvent davantage les confondre
avec les neutres. Le choix du modèle dépend donc aussi de la classe que l'application souhaite
prioriser.

## Troisième partie : métadonnées

Dans la dernière partie, nous avons testé l'apport d'informations non textuelles :

- URLs ;
- émoticônes positives et négatives ;
- emoji ;
- ponctuation ;
- emphase ;
- marqueurs d'ironie ;
- injures censurées.

![Présence des métadonnées](reports/figures/task3_metadata_presence.png)

Les associations les plus fortes sont les suivantes.

Le point d'exclamation est présent dans 33,1 % des tweets positifs, contre seulement 12,5 % des
neutres et 12,8 % des négatifs.

Les jurons non censurés apparaissent dans 13,4 % des tweets négatifs, contre moins de 2,2 % des
tweets neutres ou positifs.

Les URLs sont plus fréquentes dans les tweets neutres, avec une fréquence de 32,8 %. Cela peut
s'expliquer par les articles et les annonces factuelles.

Les émoticônes positives sont rares, mais leur polarité est très nette : dans l'échantillon
analysé, les émoticônes positives sont majoritairement positives et les émoticônes négatives sont
majoritairement négatives.

L'apport au classificateur reste toutefois limité. Le modèle textuel atteint 0,654 de macro-F1 en
validation. En ajoutant toutes les métadonnées, il atteint 0,663, soit seulement environ un point
de gain. Ce gain vient presque entièrement de la ponctuation.

Les URLs, émoticônes, injures, emphase et marqueurs d'ironie apportent peu d'information à eux
seuls. Les métadonnées seules obtiennent 0,451 de macro-F1, loin du texte seul, mais nettement
au-dessus d'une prédiction aléatoire.

Enfin, certains marqueurs sont difficiles à interpréter automatiquement. Les marqueurs explicites
d'ironie représentent moins de 0,13 % des tweets. Sur un échantillon limité, plusieurs ont été
vérifiés comme étant littéraux. De même, certains emoji peuvent avoir plusieurs sens : `😂` peut
exprimer le rire, le sarcasme ou une émotion négative selon le contexte.

## Conclusion

Pour conclure, notre projet montre que la qualité des données et le protocole d'évaluation sont
aussi importants que le choix du modèle.

Nous avons corrigé les artefacts d'encodage, retiré les conflits d'étiquetage, comparé les
prétraitements et conservé un jeu de test temporellement différent pour la comparaison finale.

Le meilleur modèle est **le SVM linéaire avec Delta TF-IDF** : il atteint 0,617 de macro-F1 sur
le test. Le CNN+LSTM obtient un meilleur macro-rappel et une meilleure reconnaissance des tweets
négatifs. Il constitue donc une alternative intéressante si l'application privilégie cette classe.

Les métadonnées peuvent améliorer légèrement le modèle, mais leur apport reste limité une fois le
texte disponible. La ponctuation est la plus utile, tandis que les détecteurs d'ironie sont
actuellement trop rares pour être fiables.

Les principales limites sont le décalage temporel, la présence de sujets spécifiques dans les
données, les embeddings entraînés sur un corpus limité et les faibles performances des détecteurs
fondés sur des règles.

Comme perspectives, nous pourrions utiliser des embeddings pré-entraînés sur un grand corpus
Twitter, tester un modèle comme BERTweet, ajouter une meilleure représentation des emoji ou
apprendre automatiquement les marqueurs d'ironie. Il serait aussi utile d'évaluer les erreurs par
période et par sujet afin de mieux mesurer la robustesse du modèle.

Merci pour votre attention.
