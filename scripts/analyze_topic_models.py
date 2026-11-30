"""Evaluate saved predictions without fitting models."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score, accuracy_score
from tweet_sentiment.statistical_analysis import paired_evaluation

PAIRS = [
    ("SVM (TF-IDF)", "SVM (TF-IDF + LDA V1)"),
    ("SVM (TF-IDF)", "SVM (TF-IDF + LDA V2)"),
    ("SVM (Delta TF-IDF)", "SVM (Delta TF-IDF + LDA V2)"),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tables", type=Path, default=Path("reports/tables"))
    parser.add_argument("--figures", type=Path, default=Path("reports/figures"))
    parser.add_argument("--n-bootstrap", type=int, default=20000)
    args = parser.parse_args()
    t, f = args.tables, args.figures
    f.mkdir(parents=True, exist_ok=True)
    p = pd.read_csv(t / "task2_topic_test_predictions.csv")
    m = pd.read_csv(t / "task2_topic_models_comparison.csv").set_index("model")
    keywords = pd.read_csv(t / "task2_lda_v2_keywords.csv")
    if p.idf.duplicated().any() or p.isna().any().any():
        raise ValueError("Duplicate IDs or missing prediction values.")
    for name, row in m.iterrows():
        if not np.isclose(f1_score(p.polarity, p[name], labels=[-1,0,1], average="macro"),
                          row.test_macro_f1, atol=1e-10, rtol=0):
            raise ValueError(f"Macro-F1 mismatch: {name}")
        if not np.isclose(accuracy_score(p.polarity, p[name]), row.test_accuracy,
                          atol=1e-10, rtol=0):
            raise ValueError(f"Accuracy mismatch: {name}")
    rng = np.random.default_rng(42)
    rows, topics = [], []
    for a, b in PAIRS:
        result = paired_evaluation(p.polarity, p[a], p[b], rng, args.n_bootstrap)
        rows.append(dict(baseline=a, fusion=b, **result,
                         baseline_fit_seconds=m.loc[a,"fit_seconds"],
                         fusion_fit_seconds=m.loc[b,"fit_seconds"],
                         fit_ratio=m.loc[b,"fit_seconds"]/m.loc[a,"fit_seconds"]))
        for tid, g in p.groupby("topic_id_v2"):
            ac, bc = g[a] == g.polarity, g[b] == g.polarity
            fixed, new = int((~ac & bc).sum()), int((ac & ~bc).sum())
            topics.append(dict(baseline=a, fusion=b, topic_id=tid, tweet_count=len(g),
                               corrected=fixed, new_errors=new, net_correct=fixed-new,
                               baseline_error_rate=1-ac.mean(), fusion_error_rate=1-bc.mean(),
                               accuracy_gain_pp=100*(bc.mean()-ac.mean())))
    stats = pd.DataFrame(rows)
    stats.to_csv(t / "task2_fusion_statistical_analysis.csv", index=False)
    pd.DataFrame(topics).merge(keywords, on="topic_id", how="left").to_csv(
        t / "task2_fusion_topic_changes.csv", index=False)
    fig, ax = plt.subplots(figsize=(9, 3.8))
    y = np.arange(len(stats))
    ax.hlines(y, stats.ci_low_pp, stats.ci_high_pp, color="#AE8DF5", linewidth=3)
    ax.scatter(stats.gain_macro_f1_pp, y, color="#14B8A6", zorder=3)
    ax.axvline(0, color="#64748B", linestyle="--")
    ax.set_yticks(y, stats.fusion.str.replace("SVM (", "", regex=False).str.rstrip(")"))
    ax.set_xlabel("Test Macro-F1 gain (percentage points), 95% paired bootstrap CI")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(f / "task2_fusion_bootstrap.png", dpi=180)
    plt.close(fig)
    print(stats.to_string(index=False))


if __name__ == "__main__":
    main()
