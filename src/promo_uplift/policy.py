"""Offline evaluation of targeting policies on randomised data.

Because customers were assigned to arms at random, the value of any policy
can be estimated from the customers whose actual arm matches what the policy
would have chosen, reweighted by the probability of that arm
(inverse propensity weighting).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def policy_value(outcome, actual_arm, policy_arm, propensity: dict) -> float:
    """Estimated mean outcome per customer if everyone followed `policy_arm`."""
    outcome = np.asarray(outcome, dtype=float)
    actual_arm = np.asarray(actual_arm)
    policy_arm = np.asarray(policy_arm)
    p = np.array([propensity[a] for a in policy_arm])
    match = actual_arm == policy_arm
    return float(np.mean(outcome * match / p))


def campaign_profit(
    spend, actual_arm, policy_arm, propensity: dict, margin: float, cost_per_email: float
) -> float:
    """Expected profit per customer: margin on spend minus email costs."""
    policy_arm = np.asarray(policy_arm)
    revenue = policy_value(spend, actual_arm, policy_arm, propensity)
    emails_sent = np.mean(policy_arm != "control")
    return margin * revenue - cost_per_email * emails_sent


def arm_mix(policy_arm) -> pd.Series:
    return pd.Series(policy_arm).value_counts(normalize=True)
