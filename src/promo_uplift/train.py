"""Fit the final models on the full experiment and save them.

    python -m promo_uplift.train

The per-arm T-learners (logistic regression) are what the app and the API
use for ranking; the multi-arm model picks an email per customer.
"""

from __future__ import annotations

import json
from datetime import date

import joblib

from . import __version__
from .config import MODELS_DIR, TREATMENT_ARMS
from .data import features, load_hillstrom, two_arm
from .models import MultiArmModel, TLearner

OUTCOME = "visit"


def main():
    df = load_hillstrom()
    MODELS_DIR.mkdir(exist_ok=True)

    for arm in TREATMENT_ARMS:
        data = two_arm(df, arm)
        model = TLearner("logreg").fit(features(data), data[OUTCOME], data["treatment"])
        joblib.dump(model, MODELS_DIR / f"t_learner_{arm}.joblib")

    multi = MultiArmModel().fit(features(df), df[OUTCOME], df["arm"])
    joblib.dump(multi, MODELS_DIR / "multi_arm.joblib")

    meta = {
        "version": __version__,
        "trained_on": date.today().isoformat(),
        "outcome": OUTCOME,
        "n_customers": int(len(df)),
        "models": sorted(p.name for p in MODELS_DIR.glob("*.joblib")),
    }
    (MODELS_DIR / "metadata.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
