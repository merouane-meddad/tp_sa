# Projection du projet — Analyse de sentiment de tweets

## Résumé exécutif

Ce projet compare trois approches pour prédire le sentiment des tweets : une analyse descriptive
du corpus, des classificateurs classiques à partir de représentations textuelles, et des réseaux
récurrents avec embeddings. Les tweets appartiennent à trois classes : **négatif (-1)**, **neutre
(0)** et **positif (+1)**.

Le résultat principal est que la méthode la plus efficace reste relativement simple :
**SVM linéaire avec Delta TF-IDF** atteint **0,617 de macro-F1 sur le test**. Les modèles
CNN+LSTM et LSTM obtiennent de meilleurs rappels globaux et négatifs, mais ne dépassent pas le
SVM sur macro-F1. Les métadonnées ajoutent peu d'information au texte : environ **+0,1 point**
de macro-F1 en validation, presque entièrement grâce à la ponctuation.

## Objectifs et organisation

- **Tâche 1 — Analyse descriptive** : distributions, longueurs, mots et n-grammes, hashtags,
  mentions et marqueurs visibles.
- **Tâche 2 — Classification** : nettoyage, prétraitement, TF-IDF, Delta TF-IDF, word2vec pondéré,
  SVM, régression logistique, Naive Bayes, vote majoritaire, MLP, RNN, LSTM et CNN+LSTM.
- **Tâche 3 — Métadonnées** : URLs, émoticônes, emoji, ponctuation, emphase, ironie et injures
  censurées, puis ablation pour mesurer leur apport au classificateur.

Le projet suit un protocole reproductible : graine fixée à 42, validation croisée à 5 plis,
séparation 90 % / 10 % stratifiée, poids de classes équilibrés et fichier de test conservé pour
une comparaison finale unique.

## Tâche 1 — Ce que le corpus révèle

### Qualité et représentation du corpus

Le corpus d'entraînement contient **50 306 tweets**. L'analyse de qualité a identifié :

- 686 lignes exactement dupliquées ;
- 87 textes associés à des étiquettes contradictoires ;
- environ 1,5 % de lignes répétées ou conflictuelles ;
- des artefacts d'encodage dans environ **37 %** des textes bruts.

Le chargeur corrige notamment les échappements JSON, les entités HTML, les guillemets CSV et les
mojibakes du jeu de test. Pour l'apprentissage, les conflits sont retirés, les doublons sont
réduits à une occurrence et 49 421 exemples sont conservés.

Le détail exhaustif de chaque étape, avec le nombre de lignes modifiées ou supprimées, est présenté
dans [Prétraitement des données](reports/PREPROCESSING.md).

### Déséquilibre et décalage temporel

Le jeu d'entraînement couvre principalement 2011–2015, tandis que le test provient de novembre-
décembre 2016. Cette différence s'accompagne d'un changement important de distribution :

| Classe | Train | Test |
|---|---:|---:|
| Négatif | 15,6 % | 32,3 % |
| Neutre | 44,9 % | 48,3 % |
| Positif | 39,6 % | 19,3 % |

Le test contient donc deux fois plus de tweets négatifs et deux fois moins de tweets positifs que
le train. L'accuracy seule serait trompeuse ; le projet privilégie correctement le macro-F1,
le macro-rappel et le F1-PN.

![Distribution des classes](reports/figures/task1_class_distribution.png)

*Figure 1 — La distribution des classes change fortement entre l'entraînement et le test.*

### Longueur

Les différences de longueur sont réelles statistiquement mais pratiquement négligeables :

- négatifs : médiane 127 caractères et 21 mots ;
- neutres : médiane 125 caractères et 20 mots ;
- positifs : médiane 121 caractères et 20 mots.

Avec ε² inférieur à 0,006, moins de 1 % de la variation est associée à la classe. La longueur
peut donc avoir une valeur marginale, mais ne constitue pas un bon attribut séparateur seul.

![Distribution des longueurs](reports/figures/task1_lengths.png)

*Figure 2 — Les distributions de longueur se chevauchent fortement.*

### Mots, sujets et polarité

Les mots fréquents décrivent surtout les sujets de collecte : événements sportifs, sorties,
concerts, dates et actualité. Les négations sont particulièrement importantes : *not*, *no* et
*don't* sont deux à trois fois plus fréquentes dans les tweets négatifs, ce qui justifie de ne pas
les retirer comme mots vides.

Le Delta TF-IDF donne une séparation nettement plus utile que les fréquences brutes. Les termes
positifs sont souvent évaluatifs (*enjoying*, *excellent*, *amazing*, *gorgeous*, *lovely*),
tandis que les termes négatifs mêlent l'évaluation (*horrible*, *worst*, *racist*) et le vocabulaire
judiciaire ou violent (*manslaughter*, *terror*, *prison*, *syria*). Une partie du signal vient
donc du sujet plutôt que de l'opinion exprimée.

![Termes polarisés](reports/figures/task1_polar_terms.png)

*Figure 3 — Delta TF-IDF met en évidence des termes d'opinion et des mots liés à des sujets
historiques.*

Autres visualisations descriptives :

- ![Top unigrams](reports/figures/task1_top_unigrams.png)
- ![Top bigrams](reports/figures/task1_top_bigrams.png)
- ![Nuages de mots](reports/figures/task1_wordclouds.png)

### Marqueurs visibles

Le point d'exclamation distingue surtout les tweets positifs : il apparaît dans **33,1 %** des
positifs, contre environ 12,5–12,8 % des neutres et négatifs. Les URLs sont plus fréquentes dans
les neutres (**32,8 %**) et les émoticônes ASCII positives sont rares mais associées aux positifs
(environ 7,5 %).

L'entraînement ne contient aucun emoji, alors que le test en contient dans 4 à 15 % des tweets
selon la classe. C'est un changement de domaine supplémentaire.

![Marqueurs visibles](reports/figures/task1_marker_rates.png)

*Figure 4 — Exclamation, URLs et émoticônes présentent des associations différentes avec la polarité.*

## Tâche 2 — Comparaison des modèles

### Prétraitement

Conserver les mots vides tout en appliquant la lemmatisation donne le meilleur prétraitement testé
pour la régression logistique : **0,643 de macro-F1 CV**, contre 0,638 sans retrait des mots vides.
Retirer les mots vides réduit fortement le vocabulaire, de 96 615 à 66 889 termes, sans améliorer
la performance. Sur des tweets courts, des mots comme *but*, *so* ou *too* peuvent porter du sens.

![Comparaison des modèles classiques](reports/figures/task2_classical_comparison.png)

*Figure 5 — Comparaison des performances des pipelines classiques.*

### Résultats

| Modèle | Val macro-F1 | Test macro-F1 | Test macro-rappel |
|---|---:|---:|---:|
| SVM linéaire — Delta TF-IDF | 0,658 | **0,617** | 0,614 |
| CNN+LSTM — word2vec | 0,651 | 0,613 | **0,622** |
| LSTM — word2vec | 0,650 | 0,609 | 0,620 |
| SVM linéaire — TF-IDF | 0,656 | 0,606 | 0,606 |
| Vote NB + SVM + ME | 0,656 | 0,610 | 0,611 |
| Régression logistique — TF-IDF | 0,654 | 0,610 | 0,613 |
| MLP — TF-IDF | 0,621 | 0,583 | 0,592 |
| RNN simple — word2vec | 0,617 | 0,572 | 0,585 |
| SVM — word2vec pondéré | 0,615 | 0,566 | 0,593 |
| Naive Bayes — TF-IDF | 0,610 | 0,585 | 0,597 |

![Comparaison de tous les modèles](reports/figures/task2_all_models_comparison.png)

*Figure 6 — Le meilleur résultat test revient au SVM Delta TF-IDF ; les modèles récurrents dominent
pour le rappel.*

### Points à retenir

1. **Delta TF-IDF est le meilleur modèle global**, avec 0,617 de macro-F1 test, soit environ
   **+1,1 point** par rapport au TF-IDF classique.
2. **Les réseaux récurrents améliorent surtout le rappel**, notamment celui des tweets négatifs.
   CNN+LSTM obtient le meilleur macro-rappel (0,622).
3. **RNN → LSTM → CNN+LSTM** confirme l'intérêt des connexions à mémoire : le RNN simple perd près
   de 4 points de macro-F1 test par rapport au meilleur récurrent.
4. **La majorité vote n'apporte rien** : ses trois membres utilisent essentiellement les mêmes
   attributs TF-IDF et commettent les mêmes erreurs.
5. **Le MLP surapprend** sur près de 30 000 n-grammes et reste derrière les modèles linéaires.
6. **Word2vec pondéré est faible** sur le corpus limité : l'embedding est entraîné sur environ
   44 000 tweets et perd une partie de l'information discriminante des n-grammes.
7. Tous les modèles perdent environ quatre points entre validation et test, principalement à cause
   du décalage temporel et thématique.

Les confusions sont dominées par **neutre ↔ polarisé**. Les confusions négatif ↔ positif restent plus
rares.

![Matrices de confusion classiques](reports/figures/task2_classical_confusions.png)

*Figure 7 — Les classiques confondent surtout les exemples neutres avec les classes polarisées.*

![Matrices de confusion des réseaux](reports/figures/task2_neural_confusions.png)

*Figure 8 — LSTM et CNN+LSTM rappellent mieux les négatifs, au prix de davantage de confusions
neutres/négatives.*

## Tâche 3 — Métadonnées

Les associations les plus fortes avec la polarité sont :

| Métadonnée | Négatif | Neutre | Positif | Interprétation |
|---|---:|---:|---:|---|
| Point d'exclamation | 12,8 % | 12,5 % | **33,1 %** | surtout positif |
| Juron non censuré | **13,4 %** | 1,8 % | 2,2 % | surtout négatif |
| Émoticône positive | 0,8 % | 1,4 % | 7,3 % | positif |
| URL | 19,7 % | **32,8 %** | 25,5 % | surtout neutre |
| Émoticône négative | 2,8 % | 0,5 % | 0,3 % | principalement négatif |

![Présence des métadonnées](reports/figures/task3_metadata_presence.png)

*Figure 9 — Les métadonnées ont des distributions très contrastées selon la polarité.*

L'apport à un classificateur linéaire est réel mais limité :

- texte seul : **0,654 macro-F1** en validation ;
- texte + toutes les métadonnées : **0,663** ;
- gain presque entièrement porté par la ponctuation ;
- émoticônes, URLs, emphase, ironie et injures prises séparément apportent peu ou font baisser
  légèrement le test.

Les détecteurs d'insultes censurées et d'ironie restent limités : les injures censurées sont très
rares, et les marqueurs explicites d'ironie apparaissent dans seulement 0,04–0,13 % des tweets.
Sur un échantillon limité, plusieurs expressions détectées comme ironiques étaient littérales.

## Projections et recommandations

### Pour une présentation du projet

- Mettre en avant la correction des artefacts d'encodage et des étiquettes contradictoires : elles
  expliquent pourquoi une analyse naïve des fréquences aurait été trompeuse.
- Présenter le décalage de distribution comme un scénario réaliste de déploiement, pas comme une
  simple différence de pourcentage.
- Comparer Delta TF-IDF, LSTM et CNN+LSTM : ils illustrent trois régimes complémentaires —
  n-grammes discriminants, mémoire séquentielle et extraction locale de motifs.
- Expliquer que l'intérêt des métadonnées est faible une fois le texte disponible : elles servent
  surtout de contrôle interprétable.

### Améliorations possibles

1. Utiliser des embeddings tweet pré-entraînés sur un grand corpus et une tokenisation compatible
   avec les hashtags, URLs, emoji et mentions.
2. Évaluer les erreurs par période et par sujet afin de quantifier directement le décalage temporel.
3. Ajouter des modèles comme BERTweet ou DistilBERT, puis comparer validation croisée et test avec
   intervalles de confiance.
4. Remplacer les détecteurs d'ironie par des modèles appris ou un jeu d'annotations plus large.
5. Construire des représentations numériques pour les emoji plutôt que de les retirer du prétraitement.
6. Tester une calibration des probabilités et des seuils par classe, utile quand les priors changent
   entre entraînement et production.

## Limites

- Les mots polarisés peuvent refléter les sujets de collecte ; ils ne garantissent pas la
  généralisation.
- Le décalage train/test introduit plusieurs biais simultanés : période, événements, vocabulaire,
  équilibre des classes et disponibilité des emoji.
- Les modèles récurrents sont entraînés avec des embeddings issus du petit corpus d'entraînement.
- Les tests statistiques sur près de 50 000 tweets peuvent être significatifs avec des effets très
  faibles.
- L'interprétation des emoji dépend fortement du contexte : `😂` peut exprimer le rire, le sarcasme
  ou une réaction négative, tandis que les pleurs peuvent aussi accompagner un sentiment positif.
