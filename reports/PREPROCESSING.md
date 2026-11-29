# Prétraitement des données

Ce document décrit chaque transformation appliquée aux fichiers bruts avant la modélisation,
avec le nombre de lignes concernées.

## Résumé du train

| Étape | Nombre de lignes après l'étape | Lignes supprimées ou modifiées |
|---|---:|---:|
| Fichier brut | 50 306 | - |
| Réparation de l'encodage | 50 306 | 18 583 lignes modifiées |
| Suppression des doublons exacts | 49 620 | 686 lignes supprimées |
| Suppression des conflits d'étiquettes | 49 440 | 180 lignes supprimées |
| Suppression des répétitions restantes | 49 422 | 18 lignes supprimées |
| Suppression du tweet de moins de 3 caractères | 49 421 | 1 ligne supprimée |
| Découpe train / validation | 44 479 train + 4 942 validation | 49 421 entrées au total |

Les 180 lignes supprimées lors de l'étape des conflits comprennent les tweets associés à un
identifiant ou à un texte portant plusieurs étiquettes : 84 identifiants et 87 textes sont
concernés.

## Étape 1 — Lecture et réparation de l'encodage

Le chargeur lit les fichiers comme des données TSV, ignore les lignes invalides et répare les
artefacts présents dans le texte.

- Dépliage des guillemets CSV avec doubles guillemets internes ;
- conversion des échappements JSON comme `\u2019` ;
- conversion des entités HTML comme `&amp;` ;
- remplacement des guillemets échappés et des `/` échappés ;
- correction du mojibake UTF-8 interprété comme Windows-1252.

Nombre de lignes affectées :

| Jeu | Lignes totales | Lignes dont le texte change |
|---|---:|---:|
| Train | 50 306 | 18 583 (36,94 %) |
| Test | 12 284 | 1 265 (10,30 %) |

## Étape 2 — Contrôle de la qualité

Le rapport de qualité mesure séparément les doublons exacts, les identifiants répétés, les textes
répétés et les conflits d'étiquettes.

| Anomalie | Nombre |
|---|---:|
| Lignes exactes dupliquées | 686 |
| Identifiants présents plusieurs fois | 772 |
| Identifiants avec des étiquettes contradictoires | 84 |
| Textes présents plusieurs fois | 777 |
| Textes avec des étiquettes contradictoires | 87 |
| Texte de moins de 3 caractères | 1 |

## Étape 3 — Déduplication avant modélisation

La déduplication est appliquée au train uniquement :

1. une seule copie est gardée pour chaque triplet identifiant, étiquette et texte ;
2. tous les identifiants associés à plusieurs étiquettes sont supprimés ;
3. tous les textes associés à plusieurs étiquettes sont supprimés ;
4. les répétitions restantes du même texte ou du même identifiant sont réduites à une occurrence ;
5. le texte de un caractère `"0"` est supprimé.

À la fin de cette procédure, le corpus d'entraînement passe de 50 306 à **49 421 tweets**.

## Étape 4 — Nettoyage du texte

Le nettoyage commun normalise le texte avant la tokenisation :

- URLs remplacées par le jeton `URL` ;
- mentions remplacées par le jeton `USER` ;
- symbole `#` retiré tout en conservant le mot-clé ;
- émoticônes positives remplacées par `EMOPOS` ;
- émoticônes négatives remplacées par `EMONEG` ;
- apostrophes typographiques remplacées par l'apostrophe ASCII ;
- texte converti en minuscules ;
- répétitions de lettres réduites, par exemple `soooo` devient `soo` ;
- espaces multiples normalisés.

Nombre de lignes dont le texte est modifié par ce nettoyage :

| Jeu | Lignes totales | Lignes modifiées |
|---|---:|---:|
| Train | 50 306 | 49 810 |
| Test | 12 284 | 12 148 |

Ces comptes représentent les transformations du nettoyeur commun. Les URLs, mentions et hashtags
peuvent apparaître ensemble dans une même ligne ; ils ne sont donc pas additionnés comme des
anomalies indépendantes.

## Étape 5 — Normalisation optionnelle

Trois variantes sont comparées pour les modèles classiques :

| Variante | Effet |
|---|---|
| Nettoyage seul | Conservation des mots vides |
| Retrait des mots vides | Suppression des mots anglais fréquents |
| Lemmatisation | Remplacement des mots par leur lemme |
| Racinisation | Réduction des mots à leur racine |

Les négations sont conservées, même dans les variantes qui retirent les mots vides. Ainsi,
`not`, `no`, `don't` et les négations similaires restent disponibles.

La meilleure variante conserve les mots vides et applique la lemmatisation : elle atteint
**0,643 de macro-F1 en validation croisée**.

## Étape 6 — Découpe pour l'entraînement

Les 49 421 lignes du train dédupliqué sont séparées avec une stratification des classes :

- 90 % : **44 479 tweets** pour l'entraînement ;
- 10 % : **4 942 tweets** pour la validation ;
- graine aléatoire : 42 ;
- test : les **12 284 lignes** restent séparées et ne sont utilisées qu'une fois pour
  l'évaluation finale.
