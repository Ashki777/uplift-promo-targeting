"""Uplift learners written on top of plain scikit-learn estimators.

Every learner exposes the same interface:
    fit(X, y, treatment) -> self
    predict(X) -> 1-D array used to rank customers (higher = target first)

For the uplift learners `predict` is an estimate of
P(y=1 | x, treated) - P(y=1 | x, control). The response model is kept as a
baseline: it ranks by P(y=1 | x, treated), which is what a standard
"who is likely to respond" model does.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import CATEGORICAL_FEATURES, NUMERIC_FEATURES, RANDOM_STATE


def make_classifier(kind: str = "logreg") -> Pipeline:
    pre = ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )
    if kind == "logreg":
        clf = LogisticRegression(max_iter=1000)
    elif kind == "gbm":
        # Shallow trees and large leaves: the signal is weak and noisy.
        clf = HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.05,
            max_leaf_nodes=15,
            min_samples_leaf=200,
            random_state=RANDOM_STATE,
        )
    else:
        raise ValueError(f"unknown model kind: {kind}")
    return Pipeline([("pre", pre), ("clf", clf)])


def _as_arrays(y, treatment):
    return np.asarray(y).astype(int), np.asarray(treatment).astype(int)


class ResponseModel:
    """Baseline: probability of responding when contacted."""

    name = "response"

    def __init__(self, kind: str = "logreg"):
        self.kind = kind

    def fit(self, X: pd.DataFrame, y, treatment):
        y, t = _as_arrays(y, treatment)
        self.model_ = make_classifier(self.kind).fit(X[t == 1], y[t == 1])
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict_proba(X)[:, 1]


class TLearner:
    """One model per group; uplift is the difference of their predictions."""

    name = "t_learner"

    def __init__(self, kind: str = "logreg"):
        self.kind = kind

    def fit(self, X: pd.DataFrame, y, treatment):
        y, t = _as_arrays(y, treatment)
        base = make_classifier(self.kind)
        self.treated_ = clone(base).fit(X[t == 1], y[t == 1])
        self.control_ = clone(base).fit(X[t == 0], y[t == 0])
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.treated_.predict_proba(X)[:, 1] - self.control_.predict_proba(X)[:, 1]


class SLearner:
    """A single model with treatment as an extra feature.

    For the linear version the treatment flag is also interacted with every
    numeric feature, otherwise a logistic regression can only learn an almost
    constant effect.
    """

    name = "s_learner"

    def __init__(self, kind: str = "logreg"):
        self.kind = kind

    def _design(self, X: pd.DataFrame, t: np.ndarray) -> pd.DataFrame:
        Z = X.copy()
        Z["treatment"] = t
        if self.kind == "logreg":
            for col in NUMERIC_FEATURES:
                Z[f"t_x_{col}"] = t * X[col].to_numpy()
        return Z

    def _model(self) -> Pipeline:
        extra = ["treatment"]
        if self.kind == "logreg":
            extra += [f"t_x_{c}" for c in NUMERIC_FEATURES]
        model = make_classifier(self.kind)
        num_cols = NUMERIC_FEATURES + extra
        model.set_params(
            pre__transformers=[
                ("num", StandardScaler(), num_cols),
                ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ]
        )
        return model

    def fit(self, X: pd.DataFrame, y, treatment):
        y, t = _as_arrays(y, treatment)
        self.model_ = self._model().fit(self._design(X, t), y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        n = len(X)
        p1 = self.model_.predict_proba(self._design(X, np.ones(n, dtype=int)))[:, 1]
        p0 = self.model_.predict_proba(self._design(X, np.zeros(n, dtype=int)))[:, 1]
        return p1 - p0


class ClassTransformation:
    """Jaskowski & Jaroszewicz (2012) class variable transformation.

    z = 1 for treated responders and control non-responders. With a 50/50
    split, uplift = 2 * P(z=1 | x) - 1. Only valid when treatment and control
    are (close to) equally sized, which holds in this experiment.
    """

    name = "class_transformation"

    def __init__(self, kind: str = "logreg"):
        self.kind = kind

    def fit(self, X: pd.DataFrame, y, treatment):
        y, t = _as_arrays(y, treatment)
        share = t.mean()
        if not 0.45 <= share <= 0.55:
            raise ValueError(f"class transformation needs a balanced split, got {share:.2f}")
        z = (y == t).astype(int)
        self.model_ = make_classifier(self.kind).fit(X, z)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return 2 * self.model_.predict_proba(X)[:, 1] - 1


LEARNERS = {
    "response": ResponseModel,
    "t_learner": TLearner,
    "s_learner": SLearner,
    "class_transformation": ClassTransformation,
}


class MultiArmModel:
    """Predicts the outcome under each arm and recommends one per customer."""

    def __init__(self, arms=("control", "mens", "womens"), kind: str = "logreg"):
        self.arms = list(arms)
        self.kind = kind

    def fit(self, X: pd.DataFrame, y, arm):
        y = np.asarray(y).astype(int)
        arm = np.asarray(arm)
        self.models_ = {
            a: make_classifier(self.kind).fit(X[arm == a], y[arm == a]) for a in self.arms
        }
        return self

    def predict_outcomes(self, X: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(
            {a: m.predict_proba(X)[:, 1] for a, m in self.models_.items()}, index=X.index
        )

    def predict_uplift(self, X: pd.DataFrame) -> pd.DataFrame:
        p = self.predict_outcomes(X)
        return p.drop(columns="control").sub(p["control"], axis=0)

    def recommend(self, X: pd.DataFrame, min_uplift: float = 0.0) -> pd.Series:
        """Best email per customer, or control when no email clears `min_uplift`."""
        up = self.predict_uplift(X)
        best = up.idxmax(axis=1)
        return best.where(up.max(axis=1) > min_uplift, "control")
