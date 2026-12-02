import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from promo_uplift.config import MODELS_DIR  # noqa: E402

pytestmark = pytest.mark.skipif(
    not (MODELS_DIR / "multi_arm.joblib").exists(),
    reason="run `python -m promo_uplift.train` first",
)

CUSTOMER = {
    "recency": 3,
    "history": 250.0,
    "mens": 0,
    "womens": 1,
    "zip_code": "Suburban",
    "newbie": 0,
    "channel": "Web",
}


@pytest.fixture(scope="module")
def client():
    from api.main import app

    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_score(client):
    r = client.post("/score", json={"customers": [CUSTOMER, {**CUSTOMER, "womens": 0, "mens": 1}]})
    assert r.status_code == 200
    body = r.json()
    assert len(body) == 2
    first = body[0]
    assert set(first["p_visit"]) == {"control", "mens", "womens"}
    assert set(first["uplift"]) == {"mens", "womens"}
    assert first["womens_campaign_target"] is True
    # The women's email should do more for a women's buyer than for a men's-only buyer.
    assert body[0]["uplift"]["womens"] > body[1]["uplift"]["womens"]


def test_rejects_bad_input(client):
    r = client.post("/score", json={"customers": [{**CUSTOMER, "recency": 40}]})
    assert r.status_code == 422
