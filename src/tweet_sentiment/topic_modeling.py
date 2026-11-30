
"""Reproducible LDA experiments for descriptive tweet analysis (Task 1)."""

import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import (
    CountVectorizer,
    ENGLISH_STOP_WORDS,
)
from sklearn.decomposition import LatentDirichletAllocation

from .preprocessing import clean_text, tokenize
from .config import RANDOM_STATE


# ==================================================
# 1. Preprocessing configurations
# ==================================================

TOPIC_STOP_WORDS_V1 = frozenset(ENGLISH_STOP_WORDS) | {
    "url", "user", "emopos", "emoneg",
    "rt", "amp", "http", "https",
}

TOPIC_STOP_WORDS_V2 = TOPIC_STOP_WORDS_V1 | {

    # Temporal expressions
    "today", "tomorrow", "yesterday",
    "monday", "tuesday", "wednesday",
    "thursday", "friday", "saturday",
    "sunday", "tonight",

    # Conversational expressions
    "just", "gonna", "wanna",
    "going", "really", "got",
    "get", "thing", "things",
    "make", "know", "think",
}

PREPROCESSING_CONFIGS = {
    "v1": TOPIC_STOP_WORDS_V1,
    "v2": TOPIC_STOP_WORDS_V2,
}


# ==================================================
# 2. Topic-specific tokenizer
# ==================================================

class TopicTokenizer:
    """Store the stop-word configuration with each vectorizer."""

    def __init__(self, version="v1"):

        self.version = version

        self.stop_words = frozenset(
            PREPROCESSING_CONFIGS[version]
        )

    def __call__(self, text):

        cleaned = clean_text(text)
        tokens = tokenize(cleaned)

        return [
            token.lower()
            for token in tokens
            if token.isalpha()
            and len(token) > 2
            and token.lower() not in self.stop_words
        ]


# ==================================================
# 3. LDA model training
# ==================================================

def train_topic_model(
    texts,
    n_topics=10,
    max_features=10000,
    version="v1",
    n_jobs=-1,
    max_iter=20,
    min_df=5,
):
    """Fit the vocabulary and LDA on the supplied corpus."""

    vectorizer = CountVectorizer(
        tokenizer=TopicTokenizer(version),
        token_pattern=None,
        lowercase=False,
        max_features=max_features,
        min_df=min_df,
        max_df=0.90,
        ngram_range=(1, 2),
    )

    X = vectorizer.fit_transform(texts)

    lda = LatentDirichletAllocation(
        n_components=n_topics,
        max_iter=max_iter,
        learning_method="batch",
        random_state=RANDOM_STATE,
        n_jobs=n_jobs,
    )

    lda.fit(X)

    return lda, vectorizer


# ==================================================
# 4. Topic keyword extraction
# ==================================================

def extract_topics(lda, vectorizer, n_words=10):
    """Extract the most representative terms of each topic."""

    words = vectorizer.get_feature_names_out()
    results = []

    for topic_id, weights in enumerate(lda.components_):

        top_indices = weights.argsort()[-n_words:][::-1]
        top_words = words[top_indices]

        results.append({
            "topic_id": topic_id,
            "keywords": ", ".join(top_words),
        })

    return pd.DataFrame(results)


# ==================================================
# 5. Topic assignment
# ==================================================

def assign_topics(df, lda, vectorizer):
    """Assign the dominant topic to each tweet."""

    result = df.copy()

    X = vectorizer.transform(result["text"])
    probabilities = lda.transform(X)

    result["topic_id"] = probabilities.argmax(axis=1)
    result["topic_score"] = probabilities.max(axis=1)

    # Tweets without recognized vocabulary
    empty = X.getnnz(axis=1) == 0

    result.loc[empty, "topic_id"] = -1
    result.loc[empty, "topic_score"] = np.nan

    return result


# ==================================================
# 6. Sentiment distribution by topic
# ==================================================

def sentiment_by_topic(df):
    """Compute annotated polarity distributions by topic."""

    valid = df[df["topic_id"] >= 0]

    counts = pd.crosstab(
        valid["topic_id"],
        valid["polarity"],
    )

    counts = counts.reindex(
        columns=[-1, 0, 1],
        fill_value=0,
    )

    counts.columns = [
        "negative",
        "neutral",
        "positive",
    ]

    percentages = counts.div(
        counts.sum(axis=1),
        axis=0,
    ) * 100

    percentages["tweet_count"] = counts.sum(axis=1)

    return percentages.round(2)


# ==================================================
# 7. Representative tweets
# ==================================================

def topic_examples(df, n=10):
    """Select the tweets with the highest dominant topic weight."""

    return (
        df[df["topic_id"] >= 0]
        .sort_values("topic_score", ascending=False)
        .groupby("topic_id")
        .head(n)
        .sort_values(
            ["topic_id", "topic_score"],
            ascending=[True, False],
        )
    )


# ==================================================
# 8. Topic quality diagnostics
# ==================================================

def quality_metrics(df, topics):
    """Compute descriptive topic diagnostics."""

    terms = [
        term.strip()
        for keywords in topics["keywords"]
        for term in keywords.split(",")
        if term.strip()
    ]

    valid = df[df["topic_id"] >= 0]

    sizes = valid["topic_id"].value_counts()

    return {
        "tweet_count": len(df),

        "n_topics": len(topics),

        "assigned": len(valid),

        "unassigned": len(df) - len(valid),

        "coverage": len(valid) / len(df),

        "topic_diversity": len(set(terms)) / len(terms),

        "mean_topic_score": valid["topic_score"].mean(),

        "min_topic_size": (
            int(sizes.min()) if len(sizes) else 0
        ),

        "max_topic_size": (
            int(sizes.max()) if len(sizes) else 0
        ),
    }
