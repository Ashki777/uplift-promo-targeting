"""Checks that the experiment is sound, and average treatment effects."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .config import NUMERIC_FEATURES

PRE_TREATMENT = NUMERIC_FEATURES + ["zip_code", "channel", "history_segment"]


def sample_ratio_check(arm: pd.Series) -> dict:
    """Chi-square test against an equal split between arms (sample ratio mismatch)."""
    counts = arm.value_counts().sort_index()
    chi2, p = stats.chisquare(counts.to_numpy())
    return {"counts": counts.to_dict(), "chi2": float(chi2), "p_value": float(p)}


def balance_table(df: pd.DataFrame, group_col: str = "treatment") -> pd.DataFrame:
    """Standardised mean differences of pre-treatment features.

    Categorical features are expanded to dummies. |SMD| < 0.1 is the usual
    threshold for "balanced".
    """
    X = pd.get_dummies(df.drop(columns=[group_col]), dtype=float)
    g = df[group_col].to_numpy()
    rows = []
    for col in X.columns:
        a, b = X.loc[g == 1, col], X.loc[g == 0, col]
        pooled = np.sqrt((a.var() + b.var()) / 2)
        smd = (a.mean() - b.mean()) / pooled if pooled > 0 else 0.0
        rows.append({"feature": col, "treated": a.mean(), "control": b.mean(), "smd": smd})
    return pd.DataFrame(rows)


def average_effect(y, treatment, alpha: float = 0.05) -> dict:
    """Difference in means with a normal-approximation confidence interval."""
    y = np.asarray(y, dtype=float)
    t = np.asarray(treatment, dtype=int)
    y1, y0 = y[t == 1], y[t == 0]
    diff = y1.mean() - y0.mean()
    se = np.sqrt(y1.var(ddof=1) / len(y1) + y0.var(ddof=1) / len(y0))
    z = stats.norm.ppf(1 - alpha / 2)
    return {
        "treated": y1.mean(),
        "control": y0.mean(),
        "effect": diff,
        "ci_low": diff - z * se,
        "ci_high": diff + z * se,
        "relative": diff / y0.mean() if y0.mean() else np.nan,
    }


def effect_by_segment(df: pd.DataFrame, segment_col: str, outcome: str) -> pd.DataFrame:
    """Average effect inside each value of `segment_col`."""
    rows = []
    for value, g in df.groupby(segment_col):
        res = average_effect(g[outcome], g["treatment"])
        rows.append({segment_col: value, "n": len(g), **res})
    return pd.DataFrame(rows)

