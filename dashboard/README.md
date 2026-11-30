# TweetScope 6.0 — Statistical Evaluation Edition

TweetScope is the reporting interface of the tweet sentiment analysis project. It reads existing reports and never trains models.

From the repository root:

```powershell
python -m pip install -r dashboard/requirements.txt
python -m streamlit run dashboard/app.py --server.port 8505
```

The presentation palette uses: #F8FAFC, #373636, #2563EB, #60A5FA, #14B8A6, #AE8DF5 and #4A7FF7. Negative sentiment retains a distinct red for clarity. Project team credits appear on one centered line on desktop and wrap on narrow screens. The pipeline presents the implemented topic-aware classification alongside the original tasks. Optional official logo: dashboard/assets/logo_ul.png.

## Feature Fusion Analytics

Reads `task2_topic_models_comparison.csv`, `task2_topic_weight_search.csv`, `task2_errors_by_topic.csv`, `task2_topic_test_predictions.csv` and `task2_lda_v2_keywords.csv` from `reports/tables/`. Optional confusion figure is read from `reports/figures/`. Missing reports display an explanatory message. No training is triggered by the dashboard. Statistical significance is not inferred from the test leaderboard.

### Statistical evaluation
Run `python scripts/analyze_topic_models.py` from the project root to refresh paired results, then open Feature Fusion > Statistical evaluation. The notebook `notebooks/feature_fusion_analysis.ipynb` uses the same reports. No retraining is required. Bootstrap endpoints can vary slightly across numerical environments.

## Report availability

The repository includes report CSVs and figures. The full processed tweet corpus and trained models are local artifacts; Topic Explorer can use representative examples when the full corpus is unavailable. To regenerate topic reports run `python scripts/run_task1_topics.py --version all`. To reproduce the classification reports run `python scripts/run_task2_topic_models.py` after installing the root requirements, editable package and NLTK WordNet. Statistical evaluation reads saved predictions and requires no training. The validation winner remains Delta TF-IDF; the observed test gains are not statistically established.

## AI Analyst

Open the AI Analyst page for local live sentiment prediction, exact linear SVM feature contributions, LDA topic context, baseline/fusion comparison and statistical evidence. Automatic routing uses keywords in French or English, not a generative LLM. No API key is needed. The classifier expects English tweets. Decision scores are not probabilities.

Use your trusted local Task 2 joblib bundles in `models/` and the existing reports in `reports/tables/`. Model files are not included in this patch. Install the project in editable mode (`python -m pip install -e .`) if imports fail. Run `python -m pytest tests/test_ai_analyst.py -v` to verify the core tools.

## Groq AI agent (optional)
Install `python -m pip install -r dashboard/requirements.txt`, set `GROQ_API_KEY` in your local `.env` or shell and optionally `GROQ_MODEL` (default `openai/gpt-oss-120b`). Select Groq AI agent and consent to sending the question, tweet and tool outputs to Groq. Local models remain responsible for predictions. The LLM selects allowlisted tools and synthesizes their outputs; no arbitrary code execution. Offline modes remain available. Never commit your API key. Model access and quotas depend on your Groq account.
