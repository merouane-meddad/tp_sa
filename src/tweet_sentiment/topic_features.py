
"""Topic representations and weighted feature fusion."""

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from .topic_modeling import train_topic_model


class LDATopicFeatures(BaseEstimator, TransformerMixin):
    """Learn document-topic distributions from the training corpus."""

    def __init__(
        self,
        version="v2",
        n_topics=10,
        max_features=10000,
        max_iter=20,
        min_df=5,
        n_jobs=1,
    ):
        self.version = version
        self.n_topics = n_topics
        self.max_features = max_features
        self.max_iter = max_iter
        self.min_df = min_df
        self.n_jobs = n_jobs

    def fit(self, X, y=None):

        self.lda_, self.vectorizer_ = train_topic_model(
            X,
            version=self.version,
            n_topics=self.n_topics,
            max_features=self.max_features,
            max_iter=self.max_iter,
            min_df=self.min_df,
            n_jobs=self.n_jobs,
        )

        return self

    def transform(self, X):

        check_is_fitted(self, ["lda_", "vectorizer_"])

        counts = self.vectorizer_.transform(X)

        distributions = self.lda_.transform(counts)

        empty = counts.getnnz(axis=1) == 0

        distributions[empty] = 0.0

        return distributions

    def get_feature_names_out(self, input_features=None):

        check_is_fitted(self, "lda_")

        return np.array(
            [
                f"lda_{self.version}_topic_{i}"
                for i in range(self.n_topics)
            ],
            dtype=object,
        )


def combine_features(lexical, topics, topic_weight=1.0):
    """Concatenate lexical and weighted topic features."""

    if not np.isfinite(topic_weight) or topic_weight < 0:
        raise ValueError(
            "topic_weight must be finite and non-negative."
        )

    lexical = sparse.csr_matrix(lexical)
    topics = sparse.csr_matrix(topics)

    if lexical.shape[0] != topics.shape[0]:
        raise ValueError(
            "Lexical and topic features must have the same number of rows."
        )

    return sparse.hstack(
        [lexical, topics * topic_weight],
        format="csr",
    )


def dominant_topics(distributions):
    """Return dominant topic IDs, using -1 for empty representations."""

    distributions = np.asarray(distributions)

    topic_ids = distributions.argmax(axis=1)

    empty = distributions.sum(axis=1) == 0

    topic_ids[empty] = -1

    return topic_ids
