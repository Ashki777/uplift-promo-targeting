"""Campaign planner.

    streamlit run app/streamlit_app.py
"""

import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

# Make the package importable when the app runs from a plain checkout
# (e.g. Streamlit Community Cloud) without `pip install -e .`.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from promo_uplift.config import MODELS_DIR  # noqa: E402
from promo_uplift.data import features, load_hillstrom  # noqa: E402
from promo_uplift.models import MultiArmModel  # noqa: E402
from promo_uplift.simulate import add_profit, campaign_curves  # noqa: E402

st.set_page_config(page_title="Promo targeting planner", layout="wide")

COLORS = {
    "uplift model": "#c2185b",
    "response model": "#555555",
    "rule: women's buyers first": "#e69f00",
    "random": "#999999",
}


@st.cache_data(show_spinner="Simulating campaigns on held-out customers...")
def curves(arm: str) -> pd.DataFrame:
    return campaign_curves(load_hillstrom(), arm)


@st.cache_resource(show_spinner="Training the model...")
def multi_arm_model():
    path = MODELS_DIR / "multi_arm.joblib"
    if path.exists():
        return joblib.load(path)
    df = load_hillstrom()
    return MultiArmModel().fit(features(df), df["visit"], df["arm"])


st.title("Promo targeting planner")
st.caption(
    "Who should get the email? Results are simulated on held-out customers from the "
    "Hillstrom experiment (64,000 customers, randomised), averaged over 10 splits."
)

with st.sidebar:
    st.header("Campaign")
    arm = st.radio("Email", ["womens", "mens"], format_func={"womens": "Women's email", "mens": "Men's email"}.get)
    share = st.slider("Share of customers emailed", 5, 100, 50, step=5) / 100
    st.header("Economics")
    margin = st.slider("Gross margin on sales", 0.05, 0.8, 0.30, step=0.05)
    cost = st.number_input("Cost per email ($)", 0.0, 2.0, 0.10, step=0.01)

tab_plan, tab_score = st.tabs(["Plan a campaign", "Score a customer"])

with tab_plan:
    data = add_profit(curves(arm), margin, cost)
    at_share = data[data["fraction"].round(2) == round(share, 2)].set_index("ranking")
    everyone = data[data["fraction"] == 1.0].iloc[0]

    best = at_share["extra_visits"].idxmax()
    cols = st.columns(4)
    cols[0].metric("Emails sent per 1,000", f"{share * 1000:,.0f}")
    cols[1].metric(
        "Extra visits per 1,000 (uplift model)",
        f"{at_share.loc['uplift model', 'extra_visits']:.1f}",
        f"{at_share.loc['uplift model', 'extra_visits'] / everyone['extra_visits']:.0%} of emailing everyone",
        delta_color="off",
    )
    cols[2].metric("Profit per 1,000 (uplift model)", f"${at_share.loc['uplift model', 'profit']:,.0f}")
    cols[3].metric("Profit per 1,000 (email everyone)", f"${everyone['profit']:,.0f}")

    left, right = st.columns(2)
    for col, metric, label in [
        (left, "extra_visits", "Extra visits per 1,000 customers"),
        (right, "profit", "Profit per 1,000 customers ($)"),
    ]:
        fig, ax = plt.subplots(figsize=(6, 3.8))
        for name, g in data.groupby("ranking"):
            ax.plot(g["fraction"] * 100, g[metric], label=name, color=COLORS[name],
                    lw=2.2 if name == "uplift model" else 1.2)
        ax.axvline(share * 100, color="black", lw=0.8, ls="--")
        ax.set_xlabel("% of customers emailed")
        ax.set_title(label)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8)
        col.pyplot(fig)

    st.subheader(f"At {share:.0%} of the base")
    table = at_share[["extra_visits", "extra_spend", "profit"]].rename(
        columns={"extra_visits": "extra visits", "extra_spend": "extra sales ($)", "profit": "profit ($)"}
    )
    st.dataframe(table.sort_values("extra visits", ascending=False).round(1), width="stretch")
    st.caption(
        "Visits are the modelled outcome. Sales and profit are noisier: fewer than 1% of "
        f"customers buy. Best ranking at this share: **{best}**."
    )

with tab_score:
    model = multi_arm_model()
    c1, c2, c3 = st.columns(3)
    customer = pd.DataFrame([{
        "recency": c1.slider("Months since last purchase", 1, 12, 3),
        "history": c1.number_input("Spent in the past year ($)", 0.0, 5000.0, 250.0, step=10.0),
        "mens": int(c2.checkbox("Bought men's items", True)),
        "womens": int(c2.checkbox("Bought women's items", False)),
        "newbie": int(c2.checkbox("New customer", False)),
        "zip_code": c3.selectbox("Area", ["Urban", "Surburban", "Rural"],
                                 format_func=lambda z: "Suburban" if z == "Surburban" else z),
        "channel": c3.selectbox("Channel", ["Web", "Phone", "Multichannel"]),
    }])
    p = model.predict_outcomes(customer).iloc[0]
    up = model.predict_uplift(customer).iloc[0]
    m1, m2, m3 = st.columns(3)
    m1.metric("Visit probability, no email", f"{p['control']:.1%}")
    m2.metric("Men's email", f"{p['mens']:.1%}", f"{up['mens'] * 100:+.1f} pts")
    m3.metric("Women's email", f"{p['womens']:.1%}", f"{up['womens'] * 100:+.1f} pts")
