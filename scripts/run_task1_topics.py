
"""Run Task 1 topic modeling experiments."""

import argparse
import sys
from pathlib import Path

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src"),
)

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from tweet_sentiment.config import (
    TABLES,
    FIGURES,
    MODELS,
    PROCESSED,
    ensure_output_dirs,
)

from tweet_sentiment.data import (
    load_train,
    deduplicate,
)

from tweet_sentiment.topic_modeling import (
    train_topic_model,
    extract_topics,
    assign_topics,
    sentiment_by_topic,
    topic_examples,
    quality_metrics,
)


# ==================================================
# 1. Generate experiment figures
# ==================================================

def plot_results(stats, prefix):

    colors = [
        "#d9534f",
        "#a0a0a0",
        "#2ca02c",
    ]

    # Sentiment distribution by topic

    ax = stats[
        ["negative", "neutral", "positive"]
    ].plot.barh(
        stacked=True,
        color=colors,
        figsize=(10, 6),
    )

    ax.set(
        title=f"Sentiment distribution — {prefix}",
        xlabel="Percentage (%)",
        ylabel="Topic ID",
        xlim=(0, 100),
    )

    plt.tight_layout()

    plt.savefig(
        FIGURES / f"{prefix}_sentiments.png",
        dpi=180,
    )

    plt.close()

    # Number of tweets by topic

    ax = stats["tweet_count"].plot.bar(
        color="steelblue",
        figsize=(10, 5),
    )

    ax.set(
        title=f"Topic distribution — {prefix}",
        xlabel="Topic ID",
        ylabel="Tweets",
    )

    plt.tight_layout()

    plt.savefig(
        FIGURES / f"{prefix}_distribution.png",
        dpi=180,
    )

    plt.close()


# ==================================================
# 2. Execute one LDA experiment
# ==================================================

def run_version(df, version, n_topics, n_jobs):

    prefix = f"task1_topics_{version}"

    print("\n" + "=" * 60)
    print(f"LDA EXPERIMENT — {version.upper()}")
    print("=" * 60)

    # Train LDA

    print("[1/6] Training topic model...", flush=True)

    lda, vectorizer = train_topic_model(
        df["text"],
        n_topics=n_topics,
        version=version,
        n_jobs=n_jobs,
    )

    # Extract keywords

    print("[2/6] Extracting topic keywords...")

    topics = extract_topics(lda, vectorizer)

    topics.to_csv(
        TABLES / f"{prefix}_keywords.csv",
        index=False,
    )

    print(topics.to_string(index=False))

    # Assign topics

    print("[3/6] Assigning topics to tweets...")

    enriched = assign_topics(
        df,
        lda,
        vectorizer,
    )

    enriched.to_csv(
        PROCESSED / f"tweets_with_topics_{version}.csv",
        index=False,
    )

    # Sentiment analysis

    print("[4/6] Computing sentiment distributions...")

    stats = sentiment_by_topic(enriched)

    stats = stats.join(
        topics.set_index("topic_id")
    )

    stats.to_csv(
        TABLES / f"{prefix}_sentiments.csv"
    )

    # Representative examples

    examples = topic_examples(enriched)

    examples.to_csv(
        TABLES / f"{prefix}_examples.csv",
        index=False,
    )

    # Quality metrics

    print("[5/6] Computing topic diagnostics...")

    metrics = {
        "version": version,
        **quality_metrics(enriched, topics),
    }

    pd.DataFrame([metrics]).to_csv(
        TABLES / f"{prefix}_metrics.csv",
        index=False,
    )

    # Save the trained model

    joblib.dump(
        {
            "model": lda,
            "vectorizer": vectorizer,
            "version": version,
        },
        MODELS / f"lda_{version}.joblib",
    )

    # Generate figures

    print("[6/6] Generating figures...")

    plot_results(stats, prefix)

    print("\nExperiment summary:")
    print(pd.Series(metrics).to_string())

    return metrics


# ==================================================
# 3. Compare V1 and V2
# ==================================================

def compare_versions(rows):

    comparison = pd.DataFrame(rows)

    comparison.to_csv(
        TABLES / "task1_topics_comparison.csv",
        index=False,
    )

    print("\n" + "=" * 60)
    print("LDA V1 VS LDA V2")
    print("=" * 60)

    print(comparison.to_string(index=False))

    metrics = [
        "topic_diversity",
        "coverage",
        "mean_topic_score",
    ]

    ax = (
        comparison
        .set_index("version")[metrics]
        .plot.bar(
            figsize=(9, 5),
            rot=0,
        )
    )

    ax.set(
        ylim=(0, 1.05),
        ylabel="Proportion",
        title="LDA descriptive diagnostics",
    )

    plt.tight_layout()

    plt.savefig(
        FIGURES / "task1_topics_comparison.png",
        dpi=180,
    )

    plt.close()


# ==================================================
# 4. Main entry point
# ==================================================

def main():

    parser = argparse.ArgumentParser(
        description="Topic-based sentiment analysis"
    )

    parser.add_argument(
        "--version",
        choices=["v1", "v2", "all"],
        default="all",
    )

    parser.add_argument(
        "--n-topics",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--n-jobs",
        type=int,
        default=1,
    )

    args = parser.parse_args()

    ensure_output_dirs()

    print("Loading training dataset...")

    df = deduplicate(load_train())

    print(f"Number of tweets: {len(df):,}")

    versions = (
        ["v1", "v2"]
        if args.version == "all"
        else [args.version]
    )

    results = []

    for version in versions:

        metrics = run_version(
            df=df,
            version=version,
            n_topics=args.n_topics,
            n_jobs=args.n_jobs,
        )

        results.append(metrics)

    if args.version == "all":

        compare_versions(results)

    else:

        # Remove stale comparison after a partial run

        paths = [
            TABLES / "task1_topics_comparison.csv",
            FIGURES / "task1_topics_comparison.png",
        ]

        for path in paths:
            path.unlink(missing_ok=True)

    print("\nTopic analysis completed successfully!")


if __name__ == "__main__":
    main()
