"""Paired evaluation of sentiment classifiers."""
import numpy as np
from scipy.stats import binomtest


def macro_f1_from_confusion(cm):
    cm = np.asarray(cm)
    denom = cm.sum(-1) + cm.sum(-2)
    return np.divide(
        2 * np.diagonal(cm, axis1=-2, axis2=-1), denom,
        out=np.zeros_like(denom, dtype=float), where=denom != 0,
    ).mean(-1)


def paired_evaluation(y, baseline, fusion, rng, n_boot=20000):
    y, baseline, fusion = map(np.asarray, (y, baseline, fusion))
    if y.ndim != 1 or y.shape != baseline.shape or y.shape != fusion.shape or not len(y):
        raise ValueError("Expected nonempty aligned one-dimensional arrays.")
    if not all(np.isin(a, [-1, 0, 1]).all() for a in (y, baseline, fusion)):
        raise ValueError("Expected sentiment labels -1, 0, 1.")
    if n_boot < 1:
        raise ValueError("n_boot must be positive.")
    y, baseline, fusion = (a.astype(int) for a in (y, baseline, fusion))
    counts = np.bincount((y+1)*9+(baseline+1)*3+fusion+1, minlength=27)
    joint = counts.reshape(3, 3, 3)
    samples = rng.multinomial(len(y), counts / len(y), size=n_boot).reshape(-1, 3, 3, 3)
    gains = 100 * (macro_f1_from_confusion(samples.sum(2)) -
                   macro_f1_from_confusion(samples.sum(3)))
    gain = 100 * (macro_f1_from_confusion(joint.sum(1)) -
                  macro_f1_from_confusion(joint.sum(2)))
    a, b = baseline == y, fusion == y
    fixed, new = int((~a & b).sum()), int((a & ~b).sum())
    lo, hi = np.quantile(gains, [0.025, 0.975])
    return dict(n=len(y), gain_macro_f1_pp=gain, ci_low_pp=lo, ci_high_pp=hi,
                both_correct=int((a & b).sum()), corrected=fixed, new_errors=new,
                both_wrong=int((~a & ~b).sum()), net_correct=fixed-new,
                mcnemar_p=binomtest(fixed, fixed+new, .5).pvalue if fixed+new else 1.0)
