"""Campaign simulation used by the app: what happens if we email the top X%."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .data import features, two_arm
from .metrics import targeting_curve
from .models import ResponseModel, TLearner

FRACTIONS = np.round(np.linspace(0.05, 1.0, 20), 2)


def ranking_scores(train: pd.DataFrame, test: pd.DataFrame, arm: str, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    X_train, X_test = features(train), features(test)
    scores = {
        "uplift model": TLearner("logreg")
        .fit(X_train, train["visit"], train["treatment"])
        .predict(X_test),
        "response model": ResponseModel("logreg")
        .fit(X_train, train["visit"], train["treatment"])
        .predict(X_test),
        "random": rng.random(len(test)),
    }
    if arm == "womens":
        scores["rule: women's buyers first"] = test["womens"].to_numpy() + rng.random(len(test)) * 0.01
    return scores


def campaign_curves(df: pd.DataFrame, arm: str, n_splits: int = 10) -> pd.DataFrame:
    """Extra visits and extra spend per 1,000 customers, averaged over test splits."""
    data = two_arm(df, arm)
    strata = data["treatment"].astype(str) + data["visit"].astype(str)
    frames = []
    for seed in range(n_splits):
        train, test = train_test_split(data, test_size=0.3, random_state=seed, stratify=strata)
        for name, score in ranking_scores(train, test, arm, seed).items():
            visits = targeting_curve(test["visit"], test["treatment"], score, FRACTIONS)
            spend = targeting_curve(test["spend"], test["treatment"], score, FRACTIONS)
            frames.append(
                pd.DataFrame(
                    {
                        "ranking": name,
                        "seed": seed,
                        "fraction": FRACTIONS,
                        "extra_visits": visits["incremental_per_1000"].to_numpy(),
                        "extra_spend": spend["incremental_per_1000"].to_numpy(),
                    }
                )
            )
    out = pd.concat(frames)
    return out.groupby(["ranking", "fraction"], as_index=False)[["extra_visits", "extra_spend"]].mean()


def add_profit(curves: pd.DataFrame, margin: float, cost_per_email: float) -> pd.DataFrame:
    """Profit per 1,000 customers in the base."""
    out = curves.copy()
    out["emails"] = out["fraction"] * 1000
    out["profit"] = margin * out["extra_spend"] - cost_per_email * out["emails"]
    return out
