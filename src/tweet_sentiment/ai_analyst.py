"""Local analytical tools for sentiment prediction and interpretation."""
import numpy as np
import pandas as pd
from scipy import sparse
from .topic_features import combine_features

LABELS = {-1: 'Negative', 0: 'Neutral', 1: 'Positive'}


def route_request(question):
    text = question.casefold()
    tools = []
    for tool, words in {
        'predict': ('predict', 'sentiment', 'polarité', 'polarity', 'prédi'),
        'explain': ('explain', 'why', 'pourquoi', 'expliqu'),
        'topics': ('topic', 'context', 'thème', 'sujet', 'lda'),
        'compare': ('compare', 'compar', 'fusion', 'baseline'),
        'evidence': ('statistic', 'signific', 'bootstrap', 'mcnemar', 'coût', 'cost', 'résultat', 'result'),
    }.items():
        if any(word in text for word in words):
            tools.append(tool)
    return tools


def predict(bundle, tweet):
    vectorizer = bundle['lexical_vectorizer']
    X = vectorizer.transform([tweet])
    if bundle.get('topic_extractor') is not None:
        X = combine_features(X, bundle['topic_extractor'].transform([tweet]), bundle['topic_weight'])
    model = bundle['classifier']
    scores = np.asarray(model.decision_function(X))[0]
    label = int(model.predict(X)[0])
    return X, label, dict(zip(map(int, model.classes_), map(float, scores)))


def explain(bundle, tweet, top_n=12):
    """Exact feature contributions to the winning score minus runner-up score."""
    X, label, scores = predict(bundle, tweet)
    model = bundle['classifier']
    classes = list(model.classes_)
    rival = max((c for c in scores if c != label), key=scores.get)
    a, b = classes.index(label), classes.index(rival)
    row = sparse.csr_matrix(X).getrow(0)
    vec = bundle['lexical_vectorizer']
    if hasattr(vec, 'weights_'):
        terms = vec.vectorizer_.get_feature_names_out()
        names = [f'{term} [Delta {block}]' for block in (['negative','neutral','positive'] if vec.scheme == 'ovr' else ['pos-neg']) for term in terms]
    else:
        names = list(vec.get_feature_names_out())
    if bundle.get('topic_extractor') is not None:
        names += list(bundle['topic_extractor'].get_feature_names_out())
    if len(names) != X.shape[1]:
        raise ValueError('Feature names do not match model dimensions.')
    values = row.data * (model.coef_[a, row.indices] - model.coef_[b, row.indices])
    intercept = float(model.intercept_[a] - model.intercept_[b])
    order = np.argsort(-np.abs(values))[:top_n]
    table = pd.DataFrame({'feature': [names[row.indices[i]] for i in order], 'contribution': values[order]})
    return {'label': label, 'rival': rival, 'margin': scores[label]-scores[rival], 'intercept': intercept, 'feature_sum': float(values.sum()), 'features': table}


def topic_distribution(bundle, tweet):
    extractor = bundle['topic_extractor']
    weights = extractor.transform([tweet])[0]
    terms = extractor.vectorizer_.get_feature_names_out()
    return pd.DataFrame({'topic': range(len(weights)), 'weight': weights,
        'keywords': [', '.join(terms[np.argsort(-row)[:6]]) for row in extractor.lda_.components_]}).sort_values('weight', ascending=False)
