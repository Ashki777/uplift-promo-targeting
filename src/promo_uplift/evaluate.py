"""Repeated train/test benchmark of the uplift learners and targeting policies.

    python -m promo_uplift.evaluate

Writes reports/benchmark.csv and reports/policies.csv. Each split is
stratified on treatment and outcome so both sides keep the same mix.
"""

from __future__ import annotations

import argparse
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import REPORTS_DIR, TREATMENT_ARMS
from .data import features, load_hillstrom, two_arm
from .metrics import captured_share, qini_coefficient
from .models import LEARNERS, MultiArmModel
from .policy import campaign_profit, policy_value

FRACTIONS = (0.2, 0.3, 0.5)


def benchmark_learners(df: pd.DataFrame, outcome: str, n_splits: int) -> pd.DataFrame:
    rows = []
    for arm in TREATMENT_ARMS:
        data = two_arm(df, arm)
        strata = data["treatment"].astype(str) + data[outcome].astype(str)
        for seed in range(n_splits):
            train, test = train_test_split(
                data, test_size=0.3, random_state=seed, stratify=strata
            )
            scores = {"random": np.random.default_rng(seed).random(len(test))}
            for name, cls in LEARNERS.items():
                for kind in ("logreg", "gbm"):
                    model = cls(kind).fit(features(train), train[outcome], train["treatment"])
                    scores[f"{name}/{kind}"] = model.predict(features(test))
            for model_name, score in scores.items():
                row = {
                    "arm": arm,
                    "seed": seed,
                    "model": model_name,
                    "qini": qini_coefficient(test[outcome], test["treatment"], score),
                }
                for f in FRACTIONS:
                    row[f"captured_{int(f * 100)}"] = captured_share(
                        test[outcome], test["treatment"], score, f
                    )
                rows.append(row)
    return pd.DataFrame(rows)


def benchmark_policies(
    df: pd.DataFrame, n_splits: int, margin: float, cost_per_email: float
) -> pd.DataFrame:
    rows = []
    for seed in range(n_splits):
        train, test = train_test_split(df, test_size=0.3, random_state=seed, stratify=df["arm"])
        propensity = train["arm"].value_counts(normalize=True).to_dict()
        model = MultiArmModel().fit(features(train), train["visit"], train["arm"])
        n = len(test)
        policies = {
            "no email": np.full(n, "control"),
            "mens to all": np.full(n, "mens"),
            "womens to all": np.full(n, "womens"),
            "personalised": model.recommend(features(test)).to_numpy(),
        }
        for name, pi in policies.items():
            rows.append(
                {
                    "seed": seed,
                    "policy": name,
                    "visit": policy_value(test["visit"], test["arm"], pi, propensity),
                    "conversion": policy_value(test["conversion"], test["arm"], pi, propensity),
                    "spend": policy_value(test["spend"], test["arm"], pi, propensity),
                    "profit": campaign_profit(
                        test["spend"], test["arm"], pi, propensity, margin, cost_per_email
                    ),
                    "share_mens": np.mean(pi == "mens"),
                    "share_womens": np.mean(pi == "womens"),
                }
            )
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outcome", default="visit")
    parser.add_argument("--splits", type=int, default=10)
    parser.add_argument("--margin", type=float, default=0.3)
    parser.add_argument("--cost", type=float, default=0.1)
    args = parser.parse_args()

    warnings.filterwarnings("ignore", category=RuntimeWarning)
    df = load_hillstrom()
    REPORTS_DIR.mkdir(exist_ok=True)

    learners = benchmark_learners(df, args.outcome, args.splits)
    learners.to_csv(REPORTS_DIR / "benchmark.csv", index=False)
    summary = learners.groupby(["arm", "model"]).agg(["mean", "std"]).drop(columns="seed")
    print(summary.round(3).to_string())

    policies = benchmark_policies(df, args.splits, args.margin, args.cost)
    policies.to_csv(REPORTS_DIR / "policies.csv", index=False)
    print(policies.groupby("policy").agg(["mean", "std"]).drop(columns="seed").round(4).to_string())


if __name__ == "__main__":
    main()
