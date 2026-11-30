# TweetScope — Presentation Edition (UI 4.1)

Extract into the tp_sa repository root, replacing dashboard files and .streamlit/config.toml. Existing data, reports, models and NLP code are not included or modified.

From the repository root:

```powershell
python -m pip install -r dashboard/requirements.txt
python -m streamlit run dashboard/app.py --server.port 8505
```

The palette is sampled from the provided presentation screenshots: #F8FAFC, #373636, #2563EB, #60A5FA, #14B8A6, #AE8DF5 and #4A7FF7. Negative sentiment retains a distinct red for clarity. Project team credits appear on one centered line on desktop and wrap on narrow screens. The pipeline is explanatory; feature fusion is planned, not trained. Optional official logo: dashboard/assets/logo_ul.png.

## Feature Fusion Analytics (5.0)

Reads `task2_topic_models_comparison.csv`, `task2_topic_weight_search.csv`, `task2_errors_by_topic.csv`, `task2_topic_test_predictions.csv` and `task2_lda_v2_keywords.csv` from `reports/tables/`. Optional confusion figure is read from `reports/figures/`. Missing reports display an explanatory message. No training is triggered by the dashboard. Statistical significance is not inferred from the test leaderboard.

### Statistical evaluation
Run `python scripts/analyze_topic_models.py` from the project root to refresh paired results, then open Feature Fusion > Statistical evaluation. The notebook `notebooks/feature_fusion_analysis.ipynb` uses the same reports. No retraining is required. Bootstrap endpoints can vary slightly across numerical environments.
