"""Scoring API.

    uvicorn api.main:app --reload

POST /score with a list of customers and get, for each one, the predicted
visit probability under each arm, the uplift of each email, and whether the
customer falls in the women's campaign target group.
"""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from promo_uplift.config import FEATURES, MODELS_DIR

MODEL_FILE = MODELS_DIR / "multi_arm.joblib"
state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not MODEL_FILE.exists():
        raise RuntimeError("No trained model found. Run `python -m promo_uplift.train` first.")
    state["model"] = joblib.load(MODEL_FILE)
    meta = MODELS_DIR / "metadata.json"
    state["meta"] = json.loads(meta.read_text()) if meta.exists() else {}
    yield
    state.clear()


app = FastAPI(title="Promo uplift API", version="0.1.0", lifespan=lifespan)


class Customer(BaseModel):
    recency: int = Field(ge=1, le=12, description="Months since last purchase")
    history: float = Field(ge=0, description="Dollars spent in the past year")
    mens: Literal[0, 1] = Field(description="Bought men's merchandise in the past year")
    womens: Literal[0, 1] = Field(description="Bought women's merchandise in the past year")
    zip_code: Literal["Urban", "Suburban", "Rural"]
    newbie: Literal[0, 1] = Field(description="New customer in the past 12 months")
    channel: Literal["Phone", "Web", "Multichannel"]

    @field_validator("zip_code", mode="before")
    @classmethod
    def fix_suburban(cls, v):
        # The source data spells it "Surburban"; accept both.
        return "Suburban" if v == "Surburban" else v


class Score(BaseModel):
    p_visit: dict[str, float]
    uplift: dict[str, float]
    best_email: str
    womens_campaign_target: bool


class ScoreRequest(BaseModel):
    customers: list[Customer] = Field(min_length=1, max_length=10_000)


@app.get("/health")
def health():
    return {"status": "ok", "model": state.get("meta", {})}


@app.post("/score", response_model=list[Score])
def score(req: ScoreRequest):
    X = pd.DataFrame([c.model_dump() for c in req.customers])[FEATURES]
    X["zip_code"] = X["zip_code"].replace({"Suburban": "Surburban"})
    try:
        model = state["model"]
        p = model.predict_outcomes(X)
        up = model.predict_uplift(X)
    except KeyError:
        raise HTTPException(status_code=503, detail="Model not loaded")

    return [
        Score(
            p_visit=p.iloc[i].round(4).to_dict(),
            uplift=up.iloc[i].round(4).to_dict(),
            best_email=up.iloc[i].idxmax(),
            womens_campaign_target=bool(X["womens"].iloc[i]),
        )
        for i in range(len(X))
    ]
