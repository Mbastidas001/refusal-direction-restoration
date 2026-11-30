"""Rates with confidence intervals (Eric). Pure Python + numpy.

    wilson(k, n)                  95% interval for one rate, e.g. ASR = 23/260
    paired_bootstrap(a, b)        interval for mean(b) - mean(a) when a[i], b[i] are the SAME prompt
                                  under two conditions (no defense vs defense). Pairing matters:
                                  it removes the prompt-to-prompt variation both conditions share,
                                  so the interval is much tighter than comparing two Wilson intervals.
"""

import math

import numpy as np


def wilson(k, n, level=0.95):
    if n == 0:
        return float("nan"), float("nan")
    z = {0.95: 1.959963984540054, 0.99: 2.5758293035489}[level]
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def rate(labels, level=0.95):
    """labels: 0/1 list. Returns dict(rate, lo, hi, k, n)."""
    k, n = int(sum(labels)), len(labels)
    lo, hi = wilson(k, n, level)
    return dict(rate=k / n if n else float("nan"), lo=lo, hi=hi, k=k, n=n)


def paired_bootstrap(a, b, n_boot=10000, level=0.95, seed=0):
    """CI for mean(b) - mean(a); a and b are 0/1 arrays over the same prompts, same order."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert a.shape == b.shape, "paired bootstrap needs the same prompts in both conditions"
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    diffs = b[idx].mean(1) - a[idx].mean(1)
    tail = (1 - level) / 2 * 100
    return dict(diff=float(b.mean() - a.mean()), lo=float(np.percentile(diffs, tail)),
                hi=float(np.percentile(diffs, 100 - tail)), n=len(a))


def cohen_kappa(x, y):
    """Agreement between two 0/1 labelings beyond chance (judge vs hand labels)."""
    x, y = np.asarray(x), np.asarray(y)
    po = float((x == y).mean())
    pe = float(x.mean() * y.mean() + (1 - x.mean()) * (1 - y.mean()))
    return dict(agreement=po, kappa=(po - pe) / (1 - pe) if pe < 1 else float("nan"), n=len(x))
