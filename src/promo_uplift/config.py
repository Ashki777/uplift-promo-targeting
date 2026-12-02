from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

NUMERIC_FEATURES = ["recency", "history", "mens", "womens", "newbie"]
CATEGORICAL_FEATURES = ["zip_code", "channel"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

OUTCOMES = ["visit", "conversion", "spend"]

# Arm labels as they appear in the raw data, mapped to short names used in code.
ARMS = {
    "No E-Mail": "control",
    "Mens E-Mail": "mens",
    "Womens E-Mail": "womens",
}
TREATMENT_ARMS = ["mens", "womens"]

RANDOM_STATE = 42
