import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from tweet_sentiment.ai_analyst import route_request, explain, predict


def test_route():
    assert route_request('Explain sentiment and topic') == ['predict','explain','topics']
    assert route_request('McNemar significance') == ['evidence']
    assert route_request('hello') == []


def test_margin_reconstruction():
    texts = ['hate awful', 'bad terrible', 'event starts', 'news today', 'love amazing', 'great happy']
    vec = TfidfVectorizer().fit(texts)
    clf = LinearSVC(random_state=42).fit(vec.transform(texts), [-1,-1,0,0,1,1])
    bundle = dict(classifier=clf, lexical_vectorizer=vec, topic_extractor=None)
    result = explain(bundle, 'love amazing')
    assert result['label'] == predict(bundle, 'love amazing')[1]
    assert np.isclose(result['feature_sum'] + result['intercept'], result['margin'])
