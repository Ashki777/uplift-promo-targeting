# Who should get the promo email?

[![tests](https://github.com/Ashki777/uplift-promo-targeting/actions/workflows/tests.yml/badge.svg)](https://github.com/Ashki777/uplift-promo-targeting/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**Live demo:** [uplift-promo-targeting.streamlit.app](https://uplift-promo-targeting.streamlit.app)

Uplift modelling on a randomised email experiment: estimating who each email *changes the behaviour of*, rather than who is likely to buy anyway, and turning that into a targeting decision with a profit estimate.

![Planner app](reports/figures/app.png)

## The problem

A retailer sends promotional emails. A standard "propensity" model ranks customers by how likely they are to respond, but many of the top-ranked customers would have visited or bought without the email. Emailing them costs money and list fatigue for nothing.

The question that matters is **causal**: *how much more likely is this customer to visit because we emailed them?* That's the uplift:

```
uplift(x) = P(visit | x, email) − P(visit | x, no email)
```

## Data

Kevin Hillstrom's MineThatData E-Mail Analytics and Data Mining Challenge (2008): 64,000 customers who purchased in the last 12 months, **randomly** assigned to three groups for a two-week campaign:

| arm | customers |
|---|---|
| men's merchandise email | 21,307 |
| women's merchandise email | 21,387 |
| no email (control) | 21,306 |

Outcomes: website `visit`, `conversion` and `spend` in the two weeks after the send. The data is downloaded through [scikit-uplift](https://github.com/maks-sh/scikit-uplift) and cached in `data/raw/`.

## Results

**1. Both emails work, the men's email more.** Visit rate goes from 10.6% (no email) to 18.3% with the men's email (+7.7 pts) and 15.1% with the women's (+4.5 pts). Conversion more than doubles with the men's email (0.57% → 1.25%). Randomisation checks pass: arm sizes are consistent with an equal split (χ² p = 0.90) and all features are balanced (|SMD| < 0.1).

**2. The women's email only works for part of the base.** It lifts visits by about 7 pts among customers who bought women's items, but only +1.1 pts among men's-only buyers. The men's email works for everyone.

![Effect by segment](reports/figures/effect_by_segment.png)

**3. Uplift models beat the response model where the effect varies.** Over 10 random train/test splits, emailing the top 50% ranked by an uplift model captures **~81% of all incremental visits** from the women's email, against 64% for a standard response model and about half at random. The uplift learners won on all 10 splits. For the men's email, whose effect is almost uniform, there's nothing to find and the response model is marginally better.

![Benchmark](reports/figures/benchmark_captured50.png)

**4. A simple rule matches the model.** "Email customers who bought women's items" (about 55% of the base) captures the same share of incremental visits as the uplift model's top half. The model's value here was discovering the segment from the data; the rule is the more practical thing to deploy.

![Targeting curve](reports/figures/targeting_womens.png)

**5. Per-customer email choice doesn't pay.** A policy that picks the best email per customer is within noise of sending the men's email to everyone (+0.09 ± 0.32 pts on visits over 10 splits, evaluated offline with inverse propensity weighting).

### Recommendation

- **Men's email:** send to the whole base. At a 30% margin it stays profitable up to about $0.22 per email.
- **Women's email:** send only to customers with a women's purchase history. That keeps over 80% of the extra visits for about half the sends.
- Keep a random holdout in future campaigns so the targeting can be re-validated, and revisit conversion- and spend-based models when more purchase data is available (at a 0.9% purchase rate this experiment is too small for them).

## Approach

| step | where |
|---|---|
| Randomisation checks, average effects with CIs, effects by segment | `notebooks/01_experiment_check.ipynb` |
| Uplift learners, uplift-by-decile, Qini curves, repeated-split benchmark | `notebooks/02_uplift_models.ipynb` |
| Offline policy evaluation, profit, budget-limited targeting | `notebooks/03_targeting_policy.ipynb` |

Learners, written on top of scikit-learn in `src/promo_uplift/models.py`:

- **Response model:** baseline, P(visit | x) on emailed customers
- **T-learner:** separate models for treated and control, uplift = difference
- **S-learner:** single model with the treatment flag (and treatment × feature interactions for the linear version)
- **Class transformation** (Jaskowski & Jaroszewicz, 2012)

Each one was fitted with logistic regression and gradient boosting. Linear models matched or beat boosting throughout: with seven coarse features and a weak signal, extra flexibility mostly fits noise.

Evaluation metrics (`src/promo_uplift/metrics.py`) are implemented from scratch (the Qini curve is tested against scikit-uplift's): Qini curve, normalised Qini coefficient, uplift by decile and share of incremental outcome captured. Every model comparison is repeated over 10 stratified splits, because single-split results on a 1–2 pt effect are noisy.

**Outcome choice.** Models are trained on `visit`. Conversion (0.9%) and spend are too sparse for per-customer modelling at this sample size; they're used when evaluating policies and profit.

## Project structure

```
├── api/                    FastAPI scoring service
├── app/                    Streamlit campaign planner
├── notebooks/              analysis, in order 01 → 03
├── reports/
│   ├── benchmark.csv       learner comparison, 10 splits × 2 emails
│   ├── policies.csv        policy evaluation, 10 splits
│   └── figures/
├── src/promo_uplift/
│   ├── data.py             loading, two-arm subsets
│   ├── experiment.py       SRM test, balance, average effects
│   ├── models.py           uplift learners + multi-arm model
│   ├── metrics.py          Qini, uplift by decile, captured share
│   ├── policy.py           offline policy value (IPW), profit
│   ├── simulate.py         campaign curves used by the app
│   ├── evaluate.py         repeated-split benchmark (CLI)
│   └── train.py            trains and saves the final models (CLI)
├── tests/
├── Dockerfile
└── docker-compose.yml
```

## Running it

Python 3.10+.

```bash
git clone https://github.com/Ashki777/uplift-promo-targeting.git
cd uplift-promo-targeting

python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
pip install -e .

python -m promo_uplift.train       # downloads the data, trains and saves the models
python -m promo_uplift.evaluate    # optional: re-runs the benchmark (~1 min)
pytest

streamlit run app/streamlit_app.py # planner on http://localhost:8501
uvicorn api.main:app --reload      # API docs on http://localhost:8000/docs
```

With Docker (data download and training happen during the build):

```bash
docker compose up --build
```

### API example

```bash
curl -X POST http://localhost:8000/score \
  -H "Content-Type: application/json" \
  -d '{"customers": [{"recency": 3, "history": 250, "mens": 0, "womens": 1,
                      "zip_code": "Suburban", "newbie": 0, "channel": "Web"}]}'
```

```json
[{"p_visit": {"control": 0.1646, "mens": 0.2336, "womens": 0.2419},
  "uplift": {"mens": 0.0689, "womens": 0.0772},
  "best_email": "womens",
  "womens_campaign_target": true}]
```

## Limitations

- One two-week campaign from one retailer (2008). Effects on unsubscribes or long-term value aren't observed.
- The margin and email cost are assumptions; the planner lets you change them.
- Profit estimates rest on spend, which is driven by a few hundred buyers and has wide confidence intervals. The conclusions above rely on visits.
