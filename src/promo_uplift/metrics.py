"""Evaluation metrics for uplift models.

Uplift can't be observed for a single customer, so every metric here works on
groups: sort customers by the model score, then compare treated and control
customers inside each slice.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _sorted(y, treatment, score):
    y = np.asarray(y, dtype=float)
    t = np.asarray(treatment, dtype=int)
    order = np.argsort(-np.asarray(score), kind="mergesort")
    return y[order], t[order]


def uplift_by_bucket(y, treatment, score, n_buckets: int = 10) -> pd.DataFrame:
    """Observed uplift per score bucket (bucket 1 = highest scores)."""
    y_s, t_s = _sorted(y, treatment, score)
    bucket = np.arange(len(y_s)) * n_buckets // len(y_s) + 1
    df = pd.DataFrame({"bucket": bucket, "y": y_s, "t": t_s})

    def summarise(g):
        treated, control = g[g.t == 1].y, g[g.t == 0].y
        return pd.Series(
            {
                "n_treated": len(treated),
                "n_control": len(control),
                "rate_treated": treated.mean(),
                "rate_control": control.mean(),
            }
        )

    out = df.groupby("bucket")[["y", "t"]].apply(summarise)
    out["uplift"] = out["rate_treated"] - out["rate_control"]
    return out.reset_index()


def qini_curve(y, treatment, score):
    """Qini curve: incremental responders when targeting the top k customers.

    Q(k) = Y_t(k) - Y_c(k) * N_t(k) / N_c(k)

    Returns (k, Q(k)) for k = 0..n. The ratio is set to 0 while no control
    customer has been seen yet.
    """
    y_s, t_s = _sorted(y, treatment, score)
    n_t = np.cumsum(t_s)
    n_c = np.cumsum(1 - t_s)
    y_t = np.cumsum(y_s * t_s)
    y_c = np.cumsum(y_s * (1 - t_s))
    ratio = np.divide(n_t, n_c, out=np.zeros(len(n_t)), where=n_c > 0)
    q = y_t - y_c * ratio
    k = np.arange(len(y_s) + 1)
    return k, np.concatenate([[0.0], q])


def qini_coefficient(y, treatment, score) -> float:
    """Area between the Qini curve and the random-targeting line.

    Normalised by n * Q(n), the size of the box under the random line's end
    point, so 0 means no better than random and values are comparable across
    test sets of different sizes. Returns NaN when the overall effect is not
    positive.
    """
    k, q = qini_curve(y, treatment, score)
    if q[-1] <= 0:
        return float("nan")
    random_line = k / k[-1] * q[-1]
    return float(np.trapezoid(q - random_line, k) / (k[-1] * q[-1]))


def captured_share(y, treatment, score, fraction: float) -> float:
    """Share of all incremental outcomes captured by targeting the top `fraction`.

    Random targeting captures `fraction` on average; a useful model captures more.
    """
    y = np.asarray(y, dtype=float)
    t = np.asarray(treatment, dtype=int)
    total = y[t == 1].mean() - y[t == 0].mean()
    if total <= 0:
        return float("nan")
    y_s, t_s = _sorted(y, t, score)
    n_top = int(round(len(y_s) * fraction))
    top_y, top_t = y_s[:n_top], t_s[:n_top]
    if top_t.sum() == 0 or (1 - top_t).sum() == 0:
        return float("nan")
    uplift_top = top_y[top_t == 1].mean() - top_y[top_t == 0].mean()
    return float(uplift_top * n_top / (total * len(y_s)))


def targeting_curve(y, treatment, score, fractions=None) -> pd.DataFrame:
    """Incremental outcome per 1,000 customers in the base, by share targeted."""
    if fractions is None:
        fractions = np.linspace(0.05, 1.0, 20)
    y = np.asarray(y, dtype=float)
    t = np.asarray(treatment, dtype=int)
    y_s, t_s = _sorted(y, t, score)
    rows = []
    for f in fractions:
        n_top = int(round(len(y_s) * f))
        top_y, top_t = y_s[:n_top], t_s[:n_top]
        uplift_top = top_y[top_t == 1].mean() - top_y[top_t == 0].mean()
        rows.append({"fraction": f, "incremental_per_1000": uplift_top * f * 1000})
    return pd.DataFrame(rows)
