
"""Tests for topic representations and feature fusion."""

import numpy as np
import pytest
from scipy import sparse

from tweet_sentiment.topic_features import (
    LDATopicFeatures,
    combine_features,
    dominant_topics,
)


def test_combine_features_shape():

    lexical = sparse.csr_matrix([
        [1.0, 0.0, 0.5],
        [0.0, 1.0, 0.3],
    ])

    topics = np.array([
        [0.8, 0.2],
        [0.1, 0.9],
    ])

    combined = combine_features(
        lexical,
        topics,
    )

    assert combined.shape == (2, 5)

    assert sparse.isspmatrix_csr(combined)


def test_topic_weight():

    lexical = sparse.csr_matrix([
        [1.0, 0.5],
    ])

    topics = np.array([
        [0.8, 0.2],
    ])

    combined = combine_features(
        lexical,
        topics,
        topic_weight=2.0,
    )

    expected = np.array([
        [1.0, 0.5, 1.6, 0.4],
    ])

    np.testing.assert_allclose(
        combined.toarray(),
        expected,
    )


def test_zero_topic_weight():

    lexical = sparse.csr_matrix([
        [1.0, 0.5],
    ])

    topics = np.array([
        [0.8, 0.2],
    ])

    combined = combine_features(
        lexical,
        topics,
        topic_weight=0.0,
    )

    np.testing.assert_allclose(
        combined.toarray(),
        [[1.0, 0.5, 0.0, 0.0]],
    )


def test_invalid_weight():

    with pytest.raises(ValueError):

        combine_features(
            [[1.0]],
            [[0.5]],
            topic_weight=-1.0,
        )


def test_incompatible_rows():

    with pytest.raises(ValueError):

        combine_features(
            [[1.0], [2.0]],
            [[0.5]],
        )


def test_dominant_topics():

    distributions = np.array([
        [0.8, 0.2],
        [0.1, 0.9],
        [0.0, 0.0],
    ])

    result = dominant_topics(distributions)

    np.testing.assert_array_equal(
        result,
        [0, 1, -1],
    )


def test_lda_topic_features():

    tweets = [
        "football team match",
        "football player goal",
        "team wins football match",
        "music concert singer",
        "music album song",
        "singer releases new album",
    ]

    extractor = LDATopicFeatures(
        version="v2",
        n_topics=2,
        max_features=100,
        max_iter=3,
        min_df=1,
        n_jobs=1,
    )

    extractor.fit(tweets)

    distributions = extractor.transform(tweets)

    assert distributions.shape == (6, 2)

    assert np.all(distributions >= 0)

    np.testing.assert_allclose(
        distributions.sum(axis=1),
        np.ones(len(tweets)),
    )


def test_unknown_words():

    extractor = LDATopicFeatures(
        n_topics=2,
        max_iter=3,
        min_df=1,
        n_jobs=1,
    )

    extractor.fit([
        "football team",
        "football match",
        "music concert",
        "music singer",
    ])

    result = extractor.transform([
        "xyzunknown",
    ])

    np.testing.assert_array_equal(
        result,
        [[0.0, 0.0]],
    )


def test_transform_does_not_change_vocabulary():

    extractor = LDATopicFeatures(
        n_topics=2,
        max_iter=3,
        min_df=1,
        n_jobs=1,
    )

    extractor.fit([
        "football team",
        "music album",
        "football match",
        "music singer",
    ])

    before = extractor.vectorizer_.vocabulary_.copy()

    extractor.transform([
        "unknown validation vocabulary",
    ])

    after = extractor.vectorizer_.vocabulary_

    assert before == after
