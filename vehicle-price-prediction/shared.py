"""
shared.py - Shared model, dataset, styling, and SHAP helpers for the Streamlit app.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
from catboost import CatBoostRegressor, Pool

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "vehicle_price_model.cbm"
IMPORTANCE_PATH = BASE_DIR / "models" / "feature_importance.csv"
DATA_PATH = BASE_DIR / "data" / "car_price_dataset.csv"
REFERENCE_YEAR = 2026
MIN_YOM = 2005
MAX_YOM = 2026
TRAINING_LISTINGS = 12_448

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
        max-width: 1280px;
    }
    .hero-banner {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 55%, #0f766e 100%);
        border-radius: 16px;
        padding: 1.65rem 2rem;
        color: #f8fafc;
        margin-bottom: 1.4rem;
        border: 1px solid rgba(255, 255, 255, 0.08);
        box-shadow: 0 10px 30px rgba(15, 23, 42, 0.16);
    }
    .hero-badge {
        display: inline-block;
        background: rgba(20, 184, 166, 0.22);
        color: #5eead4;
        border: 1px solid rgba(94, 234, 212, 0.35);
        border-radius: 999px;
        padding: 0.22rem 0.75rem;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        margin-bottom: 0.6rem;
    }
    .hero-title {
        font-size: 1.95rem;
        font-weight: 750;
        margin: 0 0 0.35rem 0;
        line-height: 1.2;
        letter-spacing: -0.02em;
    }
    .hero-subtitle {
        color: #cbd5e1;
        font-size: 0.96rem;
        margin: 0 0 1rem 0;
    }
    .hero-stats {
        display: flex;
        flex-wrap: wrap;
        gap: 0.65rem;
    }
    .hero-pill {
        background: rgba(255, 255, 255, 0.08);
        border: 1px solid rgba(255, 255, 255, 0.14);
        border-radius: 10px;
        padding: 0.36rem 0.8rem;
        font-size: 0.84rem;
        color: #e2e8f0;
    }
    .valuation-card {
        background: linear-gradient(135deg, #0f766e 0%, #115e59 100%);
        border-radius: 16px;
        padding: 1.8rem 2rem;
        color: #ffffff;
        box-shadow: 0 10px 25px rgba(15, 118, 110, 0.22);
        margin-bottom: 1rem;
    }
    .valuation-label {
        font-size: 0.82rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #ccfbf1;
        font-weight: 600;
        margin-bottom: 0.3rem;
    }
    .valuation-main {
        font-size: 2.5rem;
        font-weight: 800;
        line-height: 1.1;
        margin: 0.15rem 0 0.55rem 0;
        letter-spacing: -0.02em;
    }
    .valuation-sub {
        font-size: 1.02rem;
        color: #e6fffa;
        opacity: 0.95;
    }
    .chip-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        margin: 0.8rem 0 1.1rem 0;
    }
    .spec-chip {
        background: rgba(148, 163, 184, 0.14);
        border: 1px solid rgba(148, 163, 184, 0.28);
        border-radius: 999px;
        padding: 0.28rem 0.75rem;
        font-size: 0.82rem;
        font-weight: 500;
    }
    .section-label {
        font-size: 0.8rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #64748b;
        margin: 0.65rem 0 0.35rem 0;
    }
    div[data-testid="stMetric"] {
        background: rgba(148, 163, 184, 0.08);
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 12px;
        padding: 0.85rem 1rem;
    }
    .stButton > button[kind="primary"] {
        border-radius: 10px;
        font-weight: 650;
        padding: 0.65rem 1.2rem;
        background: linear-gradient(135deg, #0f766e 0%, #0d9488 100%);
        border: none;
    }
    .stButton > button[kind="primary"]:hover {
        background: linear-gradient(135deg, #115e59 0%, #0f766e 100%);
    }
</style>
"""


@st.cache_resource
def load_model() -> CatBoostRegressor:
    model = CatBoostRegressor()
    model.load_model(str(MODEL_PATH))
    return model


@st.cache_data
def load_dataset() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    for col in ("Brand", "Model", "Gear", "Fuel Type", "Leasing", "Condition", "Town"):
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()
    return df


@st.cache_data
def load_feature_importance() -> pd.DataFrame | None:
    if IMPORTANCE_PATH.exists():
        return pd.read_csv(IMPORTANCE_PATH).sort_values("Importance", ascending=False)
    return None


def prepare_model_features(df: pd.DataFrame, model: CatBoostRegressor) -> pd.DataFrame:
    """Build the exact 13-feature DataFrame expected by vehicle_price_model.cbm."""
    work = df.copy()
    if "Date" in work.columns:
        parsed_date = pd.to_datetime(work["Date"], errors="coerce")
        ref_years = parsed_date.dt.year.fillna(REFERENCE_YEAR)
    else:
        ref_years = REFERENCE_YEAR
    work["Vehicle_Age"] = (ref_years - work["YOM"]).clip(lower=0)

    X = work[model.feature_names_].copy()
    for idx in model.get_cat_feature_indices():
        col = model.feature_names_[idx]
        X[col] = X[col].fillna("Unknown").astype(str)
    return X


def compute_single_shap(input_row: dict) -> tuple[pd.DataFrame, float]:
    """Compute exact CatBoost TreeSHAP contributions (in Lakhs) for one input vehicle."""
    model = load_model()
    X_one = pd.DataFrame([input_row])[model.feature_names_].copy()
    for idx in model.get_cat_feature_indices():
        col = model.feature_names_[idx]
        X_one[col] = X_one[col].fillna("Unknown").astype(str)

    pool = Pool(X_one, cat_features=model.get_cat_feature_indices())
    shap_matrix = model.get_feature_importance(pool, type="ShapValues")
    contribs = shap_matrix[0, :-1]
    base_value = float(shap_matrix[0, -1])

    shap_df = pd.DataFrame({
        "Feature": model.feature_names_,
        "Value": [str(input_row[f]) for f in model.feature_names_],
        "SHAP (Lakhs)": contribs,
        "Abs SHAP": np.abs(contribs),
    }).sort_values("Abs SHAP", ascending=False)
    return shap_df, base_value
