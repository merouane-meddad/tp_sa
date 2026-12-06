<div align="center">

# Agentic NLP Intelligence

### From Predictive Machine Learning to Agentic AI

**Classify. Discover. Explain. Orchestrate.**

An end-to-end NLP system for social intelligence, combining sentiment classification, thematic discovery, explainable machine learning and LLM-powered analytical tool orchestration.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/ML-Scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![PyTorch](https://img.shields.io/badge/DL-PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![XAI](https://img.shields.io/badge/XAI-Explainable%20AI-8B5CF6)
![LLM](https://img.shields.io/badge/LLM-GPT--OSS--120B-10B981)
![Groq](https://img.shields.io/badge/Agentic%20AI-Groq-F55036)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Pytest](https://img.shields.io/badge/Testing-Pytest-0A9EDC)

**62,590 raw tweets · 10 LDA topics · 5 analytical tools · GPT-OSS-120B**

[Overview](#project-overview) · [Architecture](#analytical-architecture) · [Results](#results) · [AI Analyst](#ai-analyst) · [Quick Start](#quick-start) · [Credits](#project-team)

</div>

---

## Project overview

The system turns English-language social media text into structured sentiment predictions, thematic context and inspectable analytical evidence. It combines three complementary AI capabilities:

| Pillar | Methods | Output |
|---|---|---|
| **01 — Sentiment classification** | Linear SVM, Naive Bayes, Maximum Entropy, majority voting, MLP, RNN, LSTM, CNN-LSTM; TF-IDF, Delta TF-IDF, weighted Word2Vec | Negative, neutral or positive sentiment; linear SVM feature contributions |
| **02 — Thematic intelligence** | Latent Dirichlet Allocation (LDA V1/V2), weighted lexical-topic feature fusion | Topic distributions, representative terms and sentiment by topic |
| **03 — Agentic LLM orchestration** | GPT-OSS-120B via Groq, bounded sequential function calling, offline routing | Tool-grounded analytical responses with visible evidence in Streamlit |

The LLM orchestrates analytical tools rather than replacing trained models or their numerical outputs. The project also investigates metadata, preprocessing choices and statistical reliability.

## Results at a glance

| Indicator | Reported result |
|---|---:|
| Raw corpus (before cleaning) | 62,590 tweets |
| Best validation macro-F1 (linear SVM + Delta TF-IDF) | 65.79% |
| Selected classifier test macro-F1 | 61.72% |
| CNN-LSTM test macro-recall | 62.2% |
| LDA topic diversity | 73% → 84% |
| Available analytical tools | 5 |

**Engineering decision:** retain Delta TF-IDF with linear SVM for classification and LDA for thematic analysis. Feature fusion did not establish a statistically significant improvement and increased fit cost. The optional LLM integration has partial live validation; full multi-tool reliability is not established.

See the [detailed results](reports/RESULTS.md) (in French) and [evaluation protocol](#evaluation-protocol).

---

## Dataset

Two files are expected in `data/raw/`:

| File | Purpose |
|---|---|
| `train_tweets.txt` | Training data (50,306 tweets, 2011-2015) |
| `test_tweets.txt` | Test data (12,284 tweets, Nov.-Dec. 2016) |

Each line contains three tab-separated fields (plus an optional empty one):

| Field | Type | Description |
|---|---|---|
| `idf` | integer | Tweet identifier |
| `polarity` | integer | Sentiment: `-1` negative, `0` neutral, `+1` positive |
| `text` | string | Raw tweet text |

The loader (`src/tweet_sentiment/data.py`) repairs the encoding artefacts of the raw files: CSV
quotes with doubled inner quotes, literal JSON escapes (`\u2019`), HTML entities (`&amp;`), and
"mojibake" in the test file (`ðŸ˜‚` instead of 😂). `deduplicate()` removes tweets annotated with
contradictory labels and repeated tweets before modelling.

## Tasks

1. **Descriptive analysis**: class balance (train vs test), lengths, frequent and polar words
   (improved Delta TF-IDF), hashtags and mentions, visible markers.
2. **Sentiment classification**: preprocessing comparison (stop words, lemmatisation, stemming);
   TF-IDF, Delta TF-IDF and weighted word2vec representations; Naive Bayes, linear SVM, Maximum
   Entropy and their majority vote; multilayer perceptron; simple RNN, LSTM and CNN+LSTM.
3. **Metadata analysis**: URLs, emoticons and emoji, punctuation, emphasis, irony cues, censored
   insults; chi-square / Kruskal-Wallis tests; contribution to the classifier (ablation).

### Extensions

- **Topic modeling:** LDA V1 and V2 compare general and Twitter-specific stop-word filtering; annotated sentiments are analyzed by dominant topic.
- **Topic-aware classification:** lexical features are concatenated with ten weighted LDA features and evaluated with linear SVM.
- **Paired statistical evaluation:** bootstrap confidence intervals, exact McNemar tests, prediction changes and fit costs.
- **TweetScope Analytics:** interactive Streamlit reporting for the original tasks and the extensions.
- **Explainable AI:** exact linear SVM feature contributions for the winning class relative to the runner-up.
- **Agentic AI:** optional Groq-powered function calling, with local offline routing and inspectable tool evidence.

## Analytical architecture

```mermaid
flowchart TD
    A[Raw English tweets] --> B[Cleaning and preprocessing]
    B --> C[Descriptive and metadata analysis]
    B --> D[Lexical features and ML / DL]
    B --> E[LDA topic modeling]
    D --> F[Weighted feature fusion]
    E --> F
    F --> G[Evaluation and paired statistics]
    C --> H[Reports and dashboard]
    G --> H
    D --> I[Local inference and XAI]
    E --> I
    H --> J[AI Analyst]
    I --> J
    J --> K[Optional Groq tool calling]
```

The LLM orchestrates analytical tools; it does not replace the trained classifiers or their numerical outputs.

## Project structure

```
tweet-sentiment/
├── data/
│   ├── raw/                 # train_tweets.txt, test_tweets.txt
│   └── processed/           # cleaned or intermediate data
├── src/tweet_sentiment/
│   ├── config.py            # paths, labels, random seed, validation split
│   ├── data.py              # loading, encoding repair, deduplication, splits
│   ├── patterns.py          # shared regexes (URLs, emoticons, insults, irony)
│   ├── preprocessing.py     # cleaning, tokenisation, stop words, lemma, stem
│   ├── features.py          # Delta TF-IDF (improved) and weighted word2vec
│   ├── descriptive.py       # Task 1
│   ├── models.py            # Task 2: NB, SVM, ME, vote, MLP
│   ├── advanced_models.py   # Task 2: RNN, LSTM, CNN+LSTM (PyTorch)
│   ├── evaluation.py        # metrics, confusion matrices, error analysis
│   ├── metadata.py          # Task 3
│   ├── topic_modeling.py
│   ├── topic_features.py
│   ├── statistical_analysis.py
│   ├── ai_analyst.py        # local inference and explainability
│   └── groq_agent.py        # optional LLM tool orchestration
├── scripts/
│   ├── run_preprocessing.py
│   ├── run_task1_descriptive.py
│   ├── run_task2_models.py
│   ├── run_task2_neural.py
│   ├── run_task3_metadata.py
│   ├── run_task1_topics.py
│   ├── run_task2_topic_models.py
│   └── analyze_topic_models.py
├── notebooks/
│   ├── descriptive_analysis.ipynb   # Task 1
│   ├── models_analysis.ipynb        # Task 2
│   ├── metadata_analysis.ipynb      # Task 3
│   ├── topic_analysis.ipynb
│   ├── feature_fusion_analysis.ipynb
│   └── build_*_notebook.py          # regenerate the notebooks
├── dashboard/               # Streamlit application
├── .streamlit/              # UI configuration
├── tests/                   # pytest
├── models/                  # saved models (.joblib, .pt)
└── reports/
    ├── RESULTS.md           # summary of the results (French)
    ├── figures/             # task1_*, task2_*, task3_* plots
    └── tables/              # task1_*, task2_*, task3_* CSV outputs
```

## Quick start

### Installation

Python 3.12 is recommended (the topic-aware experiments were run with Python 3.12.2). Other Python versions depend on library compatibility.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python -m pip install -e .
python -m nltk.downloader stopwords wordnet omw-1.4
```

PyTorch is required for the neural-model workflow. Install the dependencies before running the notebooks.

### Usage

```bash
python scripts/run_task1_descriptive.py   # ~20 s
python scripts/run_task2_models.py        # ~15 min (CV + grid search); --quick reuses saved params
python scripts/run_task2_neural.py        # ~10 min on CPU
python scripts/run_task3_metadata.py      # ~6 min
pytest
```

The notebooks of Tasks 2 and 3 reuse the tables and models saved by the scripts, so run the
scripts first (or set `RETRAIN = True` / `RECOMPUTE_ABLATION = True` in their first cell).

### Reproduce the extensions

From the repository root, with the environment activated:

```bash
python scripts/run_task1_topics.py --version all --n-topics 10 --n-jobs 1
python scripts/run_task2_topic_models.py --n-topics 10 --n-jobs 1 --max-iter 20
python scripts/analyze_topic_models.py
python -m pytest -v
```

The training command creates local model artifacts. To refresh topic-level reports using existing models, run `python scripts/run_task2_topic_models.py --refresh-reports`. Statistical analysis only needs the saved CSV reports. Generated models and processed data are not tracked; regenerate them when required.

```bash
python -m pip install -r dashboard/requirements.txt
python -m streamlit run dashboard/app.py --server.port 8505
python -m nbconvert --to notebook --execute --inplace notebooks/topic_analysis.ipynb
python -m nbconvert --to notebook --execute --inplace notebooks/feature_fusion_analysis.ipynb
```

See [dashboard instructions](dashboard/README.md) for missing artifacts and report requirements.

## Evaluation protocol

- The deduplicated training file is split into 90 % train / 10 % validation (stratified, seed 42).
- Preprocessing and hyper-parameters are chosen by 5-fold cross-validation on the train part;
  the RNNs use early stopping on the validation part.
- The held-out test file is used for final evaluation, not hyperparameter selection. Its class balance differs from the training
  file (32 % negative vs 16 %), so we report **macro-F1**, **macro-recall** (official SemEval-2017
  metric) and **F1-PN** (mean F1 of positive and negative), and use balanced class weights.

## Results

See `reports/tables/task2_all_models.csv` for all metrics.

| Model | Val macro-F1 | Test macro-F1 | Test macro-recall |
|---|---|---|---|
| linear SVM (Delta TF-IDF) | 0.658 | 0.617 | 0.614 |
| linear SVM (TF-IDF) | 0.656 | 0.606 | 0.606 |
| vote NB + SVM + ME (TF-IDF) | 0.656 | 0.610 | 0.611 |
| ME / logistic regression (TF-IDF) | 0.654 | 0.610 | 0.613 |
| CNN + LSTM (word2vec init) | 0.651 | 0.612 | 0.622 |
| LSTM (word2vec init) | 0.650 | 0.609 | 0.620 |
| MLP (TF-IDF, 1 hidden layer) | 0.621 | 0.583 | 0.592 |
| simple RNN (word2vec init) | 0.617 | 0.572 | 0.585 |
| linear SVM (weighted word2vec) | 0.615 | 0.566 | 0.593 |
| NB (TF-IDF) | 0.610 | 0.585 | 0.597 |

Main observations: Delta TF-IDF gives the best linear model; LSTM-based networks have the best
recall on the negative class and the best macro-recall; the simple RNN is clearly below the LSTM
(vanishing gradients); the majority vote does not beat its best member. Metadata add about one
point of validation macro-F1, almost entirely through punctuation.

## Limitations

- The test set comes from a later period with different topics: every model loses about 4 points
  between validation and test.
- Irony and censored-insult detectors are rule-based. They were checked by hand on samples
  (`task3_validation_samples.csv`): explicit irony markers are rare and often literal.
- word2vec is trained on the 44,000 training tweets only. Embeddings pre-trained on large tweet
  corpora would likely improve the neural models.

## Topic-aware results

LDA topic diversity increased from 73% to 84% (descriptive corpus: 49,421 tweets). The classification experiment uses 44,478 training, 4,943 validation and 12,284 test tweets. All feature learners are fitted on training only. Six positive topic weights are compared on validation; all three fusion variants select 0.1. Delta TF-IDF alone remains the validation winner (65.79% macro-F1). Its LDA V2 fusion reaches 61.82% test macro-F1 versus 61.72% for the baseline. All three paired 95% bootstrap intervals include zero and McNemar p-values exceed 0.05. The gain is not statistically established. The Delta fusion recorded approximately 18.76 times the baseline fit cost; this is not inference latency or total pipeline time. Two full local runs reproduced the displayed scores, not evidence of robustness to new splits.

Keep Delta TF-IDF for classification and LDA for descriptive analysis under this protocol. See [detailed results](reports/RESULTS.md).


## AI Analyst

Agentic NLP Intelligence combines classical NLP and an optional LLM interface without retraining models during interaction.

| Tool | Purpose |
|---|---|
| `predict` | Local SVM sentiment prediction |
| `explain` | Feature contributions to the winning-versus-runner-up decision margin |
| `topics` | LDA topic distribution and representative terms |
| `compare` | Baseline versus topic-fusion prediction |
| `evidence` | Absolute model scores, bootstrap intervals, McNemar tests and fit costs |

For a linear SVM, a feature's contribution to the difference between two decision scores is `x_j * (w_pred,j - w_rival,j)`. The intercept difference completes the reconstruction. These contributions are not causal explanations, and decision scores are not calibrated probabilities.

### Run the dashboard

```powershell
python -m pip install -r dashboard/requirements.txt
python -m streamlit run dashboard/app.py --server.port 8505
```

Open <http://localhost:8505>. Pages: Overview, NLP Pipeline, Topic Explorer, NLP Experiments, Model Performance, Metadata Analysis, Feature Fusion and AI Analyst.

Local inference requires the trusted model bundles generated by the topic-aware training script. Reports alone are sufficient for statistical queries. No API key is required for offline mode.

### Enable Groq (optional)

Create a private `.env` file at the repository root:

```dotenv
GROQ_API_KEY=your_own_key
GROQ_MODEL=openai/gpt-oss-120b
```

Get a key from <https://console.groq.com/keys>. Model access and quotas depend on your account. Install `python-dotenv` if not already present in dashboard requirements. With the latest Groq audit patch, the dashboard loads `.env` and uses bounded, sequential tool calls. Keep `.env` ignored by Git and never commit credentials.

Choose **AI Analyst → Groq AI agent**, enter a question and optionally an English tweet, and consent to sending the input and selected tool outputs to Groq. Do not send private data. Offline mode remains available.

Example questions:

- Predict the sentiment and explain the most influential features.
- Identify the dominant topic and compare baseline and fusion predictions.
- Is feature fusion statistically significant? Recommend a model using validation scores and training costs.

**Validation status:** real Groq statistical retrieval has been demonstrated using both the comparison and paired-statistics CSVs. The assistant correctly selected Delta TF-IDF on validation, but one generated explanation incorrectly ranked its test score. The audit patch computes rankings explicitly; real multi-tool execution after that patch still requires confirmation. Raw tool evidence remains visible for human verification. LLM synthesis can be inaccurate even when retrieved data are correct.

## Feature fusion at a glance

| SVM representation | Validation macro-F1 | Test macro-F1 | Test accuracy |
|---|---:|---:|---:|
| TF-IDF | 65.65% | 60.55% | 61.56% |
| **Delta TF-IDF** | **65.79%** | 61.72% | 62.63% |
| LDA V1 only | 39.89% | 41.69% | 44.14% |
| LDA V2 only | 37.49% | 39.60% | 43.87% |
| TF-IDF + LDA V1 | 65.59% | 60.64% | 61.57% |
| TF-IDF + LDA V2 | 65.45% | 60.68% | 61.67% |
| Delta TF-IDF + LDA V2 | 65.76% | **61.82%** | **62.72%** |

| Fusion vs matching baseline | Gain (pp) | Paired 95% CI (pp) | McNemar p | Fit-time ratio |
|---|---:|---:|---:|---:|
| TF-IDF + LDA V1 | +0.0818 | [-0.1624, +0.3256] | 1.0000 | 15.02× |
| TF-IDF + LDA V2 | +0.1297 | [-0.0702, +0.3308] | 0.3288 | 30.33× |
| Delta TF-IDF + LDA V2 | +0.0956 | [-0.0745, +0.2651] | 0.3634 | 18.76× |

All intervals include zero. McNemar tests paired correctness, not macro-F1. Neither result establishes equivalence. The recommended classifier is Delta TF-IDF with linear SVM, selected on validation; LDA remains useful for descriptive context.

## Testing and reproducibility

```powershell
python -m pytest -v
python -m pip check
python -m pytest tests/test_ai_analyst.py tests/test_groq_agent.py -v
```

Groq unit tests use simulated API responses; passing them does not establish live API reliability. Saved model artifacts and processed data may need to be regenerated on a fresh clone. Never load untrusted joblib files.

## Future work

- Evaluate the classifier on an independent corpus and quantify sensitivity to data shifts.
- Investigate robustness to negation, sarcasm, spelling variation and ambiguous tweets.
- Evaluate live agent tool-selection accuracy, numerical fidelity and latency on a predefined question set.
- Explore calibrated confidence and human review for uncertain predictions.

## Project team

Université de Lorraine — collaborative NLP project, originally developed as TweetScope.

This repository is a portfolio fork of the [original project](https://github.com/merouane-meddad/tp_sa). The models, experiments and reported results originate from the collaborative work credited below.

**Kerrian Gresnel · Chaima Kacem · Merouane Meddad · Hugo Morlet · Rayan Slimani**

---

<div align="center">

**Agentic NLP Intelligence — Beyond sentiment prediction.**

*Context matters. Evidence matters. Explainability matters.*

</div>
