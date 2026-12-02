import numpy as np
import pandas as pd
import pytest

from promo_uplift.models import LEARNERS, MultiArmModel
from promo_uplift.policy import policy_value


def make_customers(n=6000, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        {
            "recency": rng.integers(1, 13, n),
            "history": rng.gamma(2, 120, n),
            "mens": rng.integers(0, 2, n),
            "womens": rng.integers(0, 2, n),
            "zip_code": rng.choice(["Urban", "Surburban", "Rural"], n),
            "newbie": rng.integers(0, 2, n),
            "channel": rng.choice(["Phone", "Web", "Multichannel"], n),
        }
    )
    t = rng.integers(0, 2, n)
    # Email only works for women's buyers.
    p = 0.1 + 0.25 * t * X["womens"]
    y = (rng.random(n) < p).astype(int)
    return X, y, t


@pytest.mark.parametrize("name", [n for n in LEARNERS if n != "response"])
@pytest.mark.parametrize("kind", ["logreg", "gbm"])
def test_uplift_learners_find_the_segment(name, kind):
    X, y, t = make_customers()
    uplift = LEARNERS[name](kind).fit(X, y, t).predict(X)
    assert uplift.shape == (len(X),)
    assert uplift[X["womens"] == 1].mean() > uplift[X["womens"] == 0].mean() + 0.1


def test_class_transformation_rejects_unbalanced_split():
    X, y, t = make_customers()
    t = (np.arange(len(t)) % 4 == 0).astype(int)
    with pytest.raises(ValueError):
        LEARNERS["class_transformation"]().fit(X, y, t)


def test_multi_arm_recommendation():
    X, y, _ = make_customers(n=20_000)
    rng = np.random.default_rng(1)
    arm = rng.choice(["control", "mens", "womens"], len(X))
    # Women's email works for women's buyers, men's email for nobody.
    p = 0.1 + 0.25 * ((arm == "womens") & (X["womens"] == 1))
    y = (rng.random(len(X)) < p).astype(int)

    model = MultiArmModel().fit(X, y, arm)
    rec = model.recommend(X, min_uplift=0.05)
    assert (rec[X["womens"] == 1] == "womens").mean() > 0.9
    assert (rec[X["womens"] == 0] == "control").mean() > 0.8


def test_policy_value_recovers_arm_means():
    rng = np.random.default_rng(2)
    arm = rng.choice(["control", "mens"], 50_000)
    y = (rng.random(len(arm)) < np.where(arm == "mens", 0.2, 0.1)).astype(int)
    prop = {"control": 0.5, "mens": 0.5}
    assert policy_value(y, arm, np.full(len(arm), "mens"), prop) == pytest.approx(0.2, abs=0.01)
    assert policy_value(y, arm, np.full(len(arm), "control"), prop) == pytest.approx(0.1, abs=0.01)
