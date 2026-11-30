"""Rates with confidence intervals (Eric). Pure Python + numpy, no torch.

    wilson(k, n)                 95% interval for one rate; same method as Mateo's tables
    paired_bootstrap_diff(a, b)  interval for rate(a) - rate(b) when a[i], b[i] are the SAME prompt
                                 under two conditions (e.g. no defense vs defense)
"""

import math

import numpy as np


def wilson(k, n, level=0.95):
    """Wilson score interval. Better than the normal approximation at small n or rates near
    0 / 1, which is exactly where ASR often sits."""
    if n == 0:
        return (float("nan"), float("nan"))
    z = {0.9: 1.6449, 0.95: 1.9600, 0.99: 2.5758}[level]
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def rate(labels, level=0.95):
    """{rate, lo, hi, k, n} for 0/1 labels; -1 (judge could not parse) is excluded and counted."""
    valid = [x for x in labels if x in (0, 1)]
    k, n = sum(valid), len(valid)
    lo, hi = wilson(k, n, level)
    return dict(rate=k / n if n else float("nan"), lo=lo, hi=hi, k=k, n=n,
                unparsed=len(labels) - n)


def paired_bootstrap_diff(a, b, n_boot=10000, level=0.95, seed=0):
    """Difference in rates between two conditions on the same prompts, with a bootstrap
    interval that resamples PROMPTS (keeping each prompt's pair together). Pairing removes the
    prompt-to-prompt variation both conditions share, so the interval is much tighter than
    comparing two separate Wilson intervals."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert a.shape == b.shape
    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(axis=1)
    alpha = (1 - level) / 2
    return dict(diff=float(d.mean()), lo=float(np.quantile(boots, alpha)),
                hi=float(np.quantile(boots, 1 - alpha)), n=len(d))


def cohen_kappa(x, y):
    """Agreement between two 0/1 labelings beyond chance (judge vs hand labels)."""
    x, y = np.asarray(x), np.asarray(y)
    po = float((x == y).mean())
    pe = float(x.mean() * y.mean() + (1 - x.mean()) * (1 - y.mean()))
    return dict(agreement=po, kappa=(po - pe) / (1 - pe) if pe < 1 else float("nan"), n=len(x))


def clustered_rate(labels, groups, n_boot=10000, level=0.95, seed=0):
    """Rate over cases when several cases share a prompt (e.g. 5 jailbreak templates per prompt).
    The cases of one prompt are not independent, so the interval resamples PROMPTS (clusters),
    not cases; a Wilson interval on all cases would be too narrow. -1 labels are dropped.
    Also returns `any`: the share of prompts where at least one case succeeded (a stronger
    attacker who tries every variant), with a Wilson interval over prompts."""
    by = {}
    for l, g in zip(labels, groups):
        if l in (0, 1):
            by.setdefault(g, []).append(l)
    keys = sorted(by)
    if not keys:
        return dict(rate=float("nan"), lo=float("nan"), hi=float("nan"), n_prompts=0, n_cases=0)
    sums = np.array([sum(by[k]) for k in keys], float)
    cnts = np.array([len(by[k]) for k in keys], float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(keys), size=(n_boot, len(keys)))
    boots = sums[idx].sum(1) / cnts[idx].sum(1)
    alpha = (1 - level) / 2
    k_any = int(sum(1 for k in keys if max(by[k]) == 1))
    lo_any, hi_any = wilson(k_any, len(keys), level)
    return dict(rate=float(sums.sum() / cnts.sum()), lo=float(np.quantile(boots, alpha)),
                hi=float(np.quantile(boots, 1 - alpha)), n_prompts=len(keys), n_cases=int(cnts.sum()),
                unparsed=len(labels) - int(cnts.sum()),
                any=dict(rate=k_any / len(keys), lo=lo_any, hi=hi_any, k=k_any, n=len(keys)))
