import numpy as np
from tweet_sentiment.statistical_analysis import paired_evaluation


def test_identical_predictions():
    y = [-1, 0, 1]
    result = paired_evaluation(y, y, y, np.random.default_rng(42), 100)
    assert result["gain_macro_f1_pp"] == 0
    assert result["mcnemar_p"] == 1
    assert result["ci_low_pp"] == result["ci_high_pp"] == 0


def test_prediction_changes():
    result = paired_evaluation([-1, 0, 1], [0, 0, -1], [-1, 1, -1],
                               np.random.default_rng(42), 100)
    assert result["corrected"] == result["new_errors"] == 1
    assert result["both_wrong"] == 1
    assert result["net_correct"] == 0
