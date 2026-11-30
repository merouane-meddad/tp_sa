# Sales Intelligence 360° | Analyse des ventes e-commerce

Projet universitaire d'analyse et d'optimisation des ventes e-commerce, réalisé à partir de données de décembre 2019.

L'objectif est d'identifier les profils d'articles, de comprendre leurs caractéristiques, de détecter les comportements atypiques et de proposer des recommandations commerciales grâce aux statistiques, au machine learning et à un assistant IA.

## 1. Organisation de l'équipe

| Membre | Responsabilité | Fichiers |
|---|---|---|
| Rayan Slimani | Nettoyage, qualité et analyse descriptive | `notebooks/01_cleaning.ipynb`, `notebooks/02_EDA.ipynb` |
| Kerrian | Analyse en composantes principales (ACP) | `notebooks/03_ACP.ipynb` |
| Hugo Morlet | Clustering, segmentation et détection d'anomalies | `notebooks/04_clusters.ipynb` |
| Merouane Meddad | Analyse prédictive et évaluation des modèles | `notebooks/05_prediction.ipynb` |
| Chaïma Kacem | Analyse prescriptive, LLM, agents IA, automatisation et dashboard | `notebooks/05b_prescription.ipynb`, `app/` |

Voir [ORGANISATION.md](ORGANISATION.md) pour la répartition détaillée.

## 2. Structure du projet

```text
tp-acp-ventes/
├── app/
│   ├── app.py                      # Dashboard principal
│   ├── llm/
│   │   └── assistant.py            # Assistant Groq et outils analytiques
│   ├── pages/
│   │   └── 1_Assistant_IA.py       # Page de l'assistant
│   └── tabs/                       # Modules du dashboard
├── data/
│   ├── raw/                        # Données initiales
│   │   └── ventes.csv
│   └── processed/                  # CSV produits par le pipeline
├── notebooks/
│   ├── 01_cleaning.ipynb
│   ├── 02_EDA.ipynb
│   ├── 03_ACP.ipynb
│   ├── 04_clusters.ipynb
│   ├── 05_prediction.ipynb
│   └── 05b_prescription.ipynb
├── src/                            # Fonctions Python partagées
├── run_pipeline.py
├── requirements.txt
├── ORGANISATION.md
├── .gitignore
├── .env                           # Clé personnelle, jamais envoyée sur Git
└── README.md
```

## 3. Installation sous Windows / VS Code

Ouvrir un terminal PowerShell **à la racine du projet**.

### Créer et activer l'environnement

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Si l'environnement `.venv` existe déjà, ne pas le recréer : il suffit de l'activer.

### Dépendances indispensables au LLM et au pipeline

Le projet utilise notamment `streamlit`, `pandas`, `groq`, `python-dotenv` et `nbconvert`. Si elles sont absentes de `requirements.txt`, installer :

```powershell
python -m pip install streamlit pandas groq python-dotenv nbconvert
```

**Pour l'équipe :** ajouter ces dépendances au fichier `requirements.txt` afin que `pip install -r requirements.txt` suffise. Les notebooks peuvent nécessiter d'autres bibliothèques déjà définies par le projet.

## 4. Produire les données avec le pipeline

La source est `data/raw/ventes.csv`. Le pipeline exécute les notebooks et produit les exports de `data/processed/`.

```powershell
python run_pipeline.py
```

Ordre d'exécution :

1. `01_cleaning` : nettoyage et préparation.
2. `02_EDA` : analyse descriptive.
3. `03_ACP` : analyse en composantes principales.
4. `04_clusters` : groupes et anomalies.
5. `05_prediction` : prédictions.
6. `05b_prescription` : recommandations commerciales.

Pour exécuter uniquement la prescription, **après avoir généré ses fichiers d'entrée** :

```powershell
python run_pipeline.py 05b
```

### Principaux fichiers générés

| Fichier dans `data/processed/` | Contenu |
|---|---|
| `ventes_propres.csv` | Ventes nettoyées |
| `articles.csv` | Indicateurs par article |
| `acp_articles.csv` | Coordonnées ACP des articles |
| `acp_axes.csv` | Variance expliquée par les axes |
| `acp_variables.csv` | Corrélations et contributions des variables |
| `clusters.csv` | Segments et anomalies |
| `predictions.csv` | Résultats prédictifs |
| `recommandations.csv` | Priorités et actions recommandées |

## 5. Configurer l'assistant IA Groq

L'assistant utilise une API Groq pour formuler des réponses en français à partir des résultats du pipeline. **Il faut une clé API personnelle** ; ne jamais l'écrire directement dans un fichier Python.

1. Créer une clé sur [Groq Console](https://console.groq.com/keys).
2. Créer un fichier `.env` **à la racine** (`tp-acp-ventes/.env`) avec :

   ```dotenv
   GROQ_API_KEY=coller_votre_cle_ici
   GROQ_MODEL=openai/gpt-oss-120b
   ```

3. S'assurer que `.gitignore` contient au minimum :

   ```gitignore
   .env
   .venv/
   __pycache__/
   .ipynb_checkpoints/
   ```

4. Vérifier la présence des modules :

   ```powershell
   python -c "from dotenv import load_dotenv; from groq import Groq; import streamlit; print('Dépendances LLM OK')"
   ```

Les modèles accessibles peuvent évoluer ou dépendre des droits du compte Groq. En cas d'erreur `model_not_found`, consulter les modèles disponibles dans la console Groq et adapter `GROQ_MODEL`.

## 6. Lancer le dashboard et utiliser l'assistant

Depuis la racine du projet :

```powershell
python -m streamlit run app/app.py
```

Ouvrir [http://localhost:8501](http://localhost:8501).

Le dashboard comprend les modules **Performance**, **Insights**, **Forecast** et **Strategy Lab** (leurs libellés peuvent dépendre de la version du dashboard). Le **bouton jaune 💬 en bas à droite** ouvre la page `app/pages/1_Assistant_IA.py`, qui charge le moteur `app/llm/assistant.py`. Un bouton permet de revenir au dashboard.

L'assistant peut, selon les CSV présents et le code en place :

- consulter le profil d'un article et ses recommandations ;
- comparer les données de deux articles ;
- analyser un cluster et les anomalies associées ;
- synthétiser les classes ABC et les priorités commerciales ;
- rappeler les limites de l'analyse prédictive.

**Exemples de questions :**

- « Explique le profil et la recommandation de l'article [identifiant]. »
- « Compare les articles [identifiant 1] et [identifiant 2]. »
- « Analyse le cluster 0 et ses anomalies. »
- « Combien d'articles appartiennent à chaque classe ABC ? »
- « Quelles sont les limites des prédictions ? »

Remplacer les identifiants entre crochets par ceux réellement présents dans les fichiers.

## 7. Méthodologie du projet

### Tâche 1.1 — Profils et segmentation

Construction d'indicateurs par article à partir des dates, clients, quantités et remises ; K-means pour repérer les profils et méthodes de détection d'anomalies pour identifier les cas atypiques.

### Tâche 1.2 — ACP et comparaison

Analyse des relations entre variables, mesure des contributions aux composantes principales et comparaison des groupes avant et après réduction des caractéristiques.

### Tâche 2 — Prédiction et prescription

`05_prediction.ipynb` explore les évolutions commerciales susceptibles d'être anticipées. `05b_prescription.ipynb` exploite les résultats calculés pour définir des priorités et proposer des actions. Les recommandations sont des aides à la décision, pas des garanties de rentabilité.

### LLM et agents analytiques

L'API Groq permet l'interaction en langage naturel. Les calculs et recherches sur les CSV sont effectués en Python : le LLM les explique et **ne doit pas inventer de chiffres**. L'automatisation planifiée du pipeline reste à documenter et valider séparément si elle est mise en place.

## 8. Limites de l'étude

Le dataset comprend 9 999 ventes, 1 361 articles, 13 secteurs clients et 12 dates distinctes entre le 13 et le 31 décembre 2019. Cette période courte limite la portée des prédictions ; elle ne permet pas d'établir une saisonnalité annuelle. Les données ne fournissent pas les coûts, les marges ou les niveaux de stock. Les recommandations reposent donc sur les indicateurs observables et les résultats des modèles, non sur une mesure complète de rentabilité.

## 9. Dépannage

| Problème | Solution |
|---|---|
| `No module named 'dotenv'` | `python -m pip install python-dotenv` |
| `No module named 'groq'` | `python -m pip install groq` |
| `jupyter-nbconvert not found` | `python -m pip install nbconvert` |
| `GROQ_API_KEY manquante` | Vérifier `tp-acp-ventes/.env`, puis redémarrer Streamlit |
| `404 model_not_found` | Vérifier les modèles autorisés par le compte Groq et `GROQ_MODEL` |
| CSV introuvable | Exécuter `python run_pipeline.py` et vérifier `data/processed/` |
| `No module named 'agent_core'` | Vérifier qu'aucun ancien import de `agent_core` ne subsiste si la version actuelle utilise uniquement `assistant.py` |
| La page IA ne s'ouvre pas | Vérifier `app/pages/1_Assistant_IA.py` et la destination de `st.switch_page` |

## 10. Reproductibilité et collaboration

Chaque membre travaille sur sa branche Git, teste ses notebooks et propose ses modifications via Pull Request. Ne jamais ajouter `.env` au dépôt, même pour la démonstration : chaque membre doit configurer sa propre clé Groq. Vérifier l'exécution du pipeline, du dashboard et de l'assistant avant toute fusion.
