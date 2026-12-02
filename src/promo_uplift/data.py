"""Loading and shaping the Hillstrom email experiment."""

import pandas as pd

from .config import ARMS, DATA_DIR, FEATURES

RAW_FILE = DATA_DIR / "raw" / "hillstrom.csv"


def load_hillstrom(cache: bool = True) -> pd.DataFrame:
    """Return the full experiment as one table with an `arm` column.

    The first call downloads the data through scikit-uplift and keeps a CSV copy
    in data/raw so later runs work offline.
    """
    if cache and RAW_FILE.exists():
        return pd.read_csv(RAW_FILE)

    from sklift.datasets import fetch_hillstrom

    bunch = fetch_hillstrom(target_col="all")
    df = pd.concat([bunch.data, bunch.target, bunch.treatment], axis=1)
    df["arm"] = df["segment"].map(ARMS)
    df = df.drop(columns="segment")

    if cache:
        RAW_FILE.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(RAW_FILE, index=False)
    return df


def two_arm(df: pd.DataFrame, arm: str) -> pd.DataFrame:
    """Keep one email arm plus control, with a 0/1 `treatment` column."""
    if arm not in ("mens", "womens"):
        raise ValueError(f"unknown arm: {arm}")
    out = df[df["arm"].isin([arm, "control"])].copy()
    out["treatment"] = (out["arm"] == arm).astype(int)
    return out.reset_index(drop=True)


def features(df: pd.DataFrame) -> pd.DataFrame:
    return df[FEATURES]
