
"""Unit tests for topic-based sentiment analysis."""

import joblib
import pandas as pd
import pytest

from tweet_sentiment.topic_modeling import (
    TopicTokenizer,
    train_topic_model,
    assign_topics,
    extract_topics,
    sentiment_by_topic,
    quality_metrics,
)


# ==================================================
# Test 1: Preprocessing and serialization
# ==================================================

def test_versions_and_serialization(tmp_path):

    tokenizer_v1 = TopicTokenizer("v1")
    tokenizer_v2 = TopicTokenizer("v2")

    text = "football tomorrow"

    assert "tomorrow" in tokenizer_v1(text)

    assert "tomorrow" not in tokenizer_v2(text)

    model_path = tmp_path / "tokenizer.joblib"

    joblib.dump(tokenizer_v1, model_path)

    restored_tokenizer = joblib.load(model_path)

    assert restored_tokenizer(text) == tokenizer_v1(text)


# ==================================================
# Test 2: Complete topic modeling pipeline
# ==================================================

def test_small_pipeline():

    df = pd.DataFrame({

        "text": [
            "football goal",
            "football match",
            "music album",
            "music concert",
            "football team",
            "music guitar",
        ],

        "polarity": [
            1, 0, 1, -1, 0, 1,
        ],

    })

    lda, vectorizer = train_topic_model(
        df["text"],
        n_topics=2,
        min_df=1,
        max_iter=2,
        n_jobs=1,
    )

    # Add a tweet containing unknown vocabulary

    unknown = pd.DataFrame({
        "text": ["zzzzzz"],
        "polarity": [0],
    })

    extra = pd.concat(
        [df, unknown],
        ignore_index=True,
    )

    result = assign_topics(
        extra,
        lda,
        vectorizer,
    )

    # Unknown tweets must not receive arbitrary topics

    assert result.iloc[-1]["topic_id"] == -1

    assert pd.isna(
        result.iloc[-1]["topic_score"]
    )

    # Sentiment distribution

    stats = sentiment_by_topic(result)

    assert stats["tweet_count"].sum() == len(df)

    percentages = stats[
        ["negative", "neutral", "positive"]
    ].sum(axis=1)

    assert all(
        abs(percentages - 100) < 0.02
    )

    # Quality metrics

    topics = extract_topics(lda, vectorizer)

    metrics = quality_metrics(result, topics)

    assert metrics["coverage"] == pytest.approx(6 / 7)

    assert 0 < metrics["topic_diversity"] <= 1
