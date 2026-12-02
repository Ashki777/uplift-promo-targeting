import numpy as np
import pytest

from promo_uplift.metrics import captured_share, qini_coefficient, qini_curve, uplift_by_bucket


@pytest.fixture
def synthetic():
    """Customers where the email only works for the first half (by x)."""
    rng = np.random.default_rng(0)
    n = 20_000
    x = rng.random(n)
    t = rng.integers(0, 2, n)
    base = 0.1
    effect = np.where(x > 0.5, 0.2, 0.0)
    y = (rng.random(n) < base + effect * t).astype(int)
    return x, t, y


def test_qini_curve_matches_sklift(synthetic):
    sklift_metrics = pytest.importorskip("sklift.metrics")
    x, t, y = synthetic
    k, q = qini_curve(y, t, x)
    k_ref, q_ref = sklift_metrics.qini_curve(y, x, t)
    # sklift only returns points where the score changes; ours has every k.
    assert np.allclose(q[k_ref.astype(int)], q_ref)


def test_qini_end_point_is_total_incremental(synthetic):
    x, t, y = synthetic
    _, q = qini_curve(y, t, x)
    expected = y[t == 1].sum() - y[t == 0].sum() * t.sum() / (1 - t).sum()
    assert q[-1] == pytest.approx(expected)


def test_good_ranking_beats_random(synthetic):
    x, t, y = synthetic
    rng = np.random.default_rng(1)
    assert qini_coefficient(y, t, x) > 0.2
    assert abs(qini_coefficient(y, t, rng.random(len(x)))) < 0.1
    assert qini_coefficient(y, t, -x) < 0


def test_captured_share(synthetic):
    x, t, y = synthetic
    # All the effect sits in the top half, so targeting it captures ~100%.
    assert captured_share(y, t, x, 0.5) == pytest.approx(1.0, abs=0.1)
    assert captured_share(y, t, -x, 0.5) == pytest.approx(0.0, abs=0.1)


def test_uplift_by_bucket(synthetic):
    x, t, y = synthetic
    table = uplift_by_bucket(y, t, x, n_buckets=10)
    assert len(table) == 10
    assert table["n_treated"].sum() + table["n_control"].sum() == len(x)
    assert table.loc[:4, "uplift"].mean() > 0.15
    assert abs(table.loc[5:, "uplift"].mean()) < 0.05
