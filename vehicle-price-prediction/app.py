"""
app.py - Sri Lankan Used Vehicle Price Prediction Frontend (Streamlit)

Modern, clean valuation app powered by the trained CatBoost model
(models/vehicle_price_model.cbm) and Sri Lankan vehicle market data
(data/car_price_dataset.csv).
"""

from pathlib import Path
import pandas as pd
import streamlit as st
from catboost import CatBoostRegressor

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "vehicle_price_model.cbm"
DATA_PATH = BASE_DIR / "data" / "car_price_dataset.csv"
REFERENCE_YEAR = 2025
MIN_YOM = 2005

st.set_page_config(
    page_title="AutoValuate LK | Vehicle Price Predictor",
    page_icon="🚘",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.6rem;
        padding-bottom: 2.5rem;
        max-width: 1240px;
    }
    .hero-banner {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 55%, #0f766e 100%);
        border-radius: 16px;
        padding: 1.75rem 2rem;
        color: #f8fafc;
        margin-bottom: 1.5rem;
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
        margin-bottom: 0.65rem;
    }
    .hero-title {
        font-size: 2rem;
        font-weight: 750;
        margin: 0 0 0.35rem 0;
        line-height: 1.2;
        letter-spacing: -0.02em;
    }
    .hero-subtitle {
        color: #cbd5e1;
        font-size: 0.98rem;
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
        padding: 0.38rem 0.8rem;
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
    for col in ("Brand", "Model", "Gear", "Fuel Type", "Leasing", "Condition"):
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()
    return df


def get_mode(series: pd.Series, default: str) -> str:
    clean = series.dropna()
    return str(clean.mode().iloc[0]) if not clean.empty else default


def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    if not MODEL_PATH.exists() or not DATA_PATH.exists():
        st.error("Missing `models/vehicle_price_model.cbm` or `data/car_price_dataset.csv`.")
        return

    model = load_model()
    df = load_dataset()

    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-badge">Sri Lanka Used Car Valuation &bull; CatBoost ML</div>
            <div class="hero-title">Used Vehicle Price Predictor</div>
            <div class="hero-subtitle">
                Configure vehicle specifications to get an instant Sri Lankan market price prediction.
            </div>
            <div class="hero-stats">
                <div class="hero-pill"><b>{len(df):,}</b> Training Listings</div>
                <div class="hero-pill"><b>{df['Brand'].nunique()}</b> Brands</div>
                <div class="hero-pill"><b>{df['Model'].nunique():,}</b> Models</div>
                <div class="hero-pill">Years: <b>{MIN_YOM} &ndash; {REFERENCE_YEAR}</b></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    left_col, right_col = st.columns([1.15, 1.05], gap="large")

    brands = sorted(df["Brand"].dropna().unique().tolist())
    default_brand_idx = brands.index("TOYOTA") if "TOYOTA" in brands else 0

    with left_col:
        with st.container(border=True):
            st.subheader("Vehicle Specifications")

            st.markdown('<div class="section-label">Vehicle Identity</div>', unsafe_allow_html=True)
            id_c1, id_c2 = st.columns(2)
            with id_c1:
                brand = st.selectbox("Brand", brands, index=default_brand_idx)
            brand_df = df[df["Brand"] == brand]
            models_for_brand = sorted(brand_df["Model"].dropna().unique().tolist())
            with id_c2:
                selected_model = st.selectbox("Model", models_for_brand)

            custom_model = ""
            if st.toggle("Enter custom model variant", value=False):
                custom_model = st.text_input(
                    "Custom Model Name",
                    value="",
                    placeholder="e.g., AXIO HYBRID G",
                ).strip()
            final_model = custom_model if custom_model else selected_model

            model_df = brand_df[brand_df["Model"] == selected_model]
            ref_df = model_df if not model_df.empty else brand_df

            st.markdown('<div class="section-label">Age &amp; Performance</div>', unsafe_allow_html=True)
            default_yom = int(ref_df["YOM"].median()) if not ref_df["YOM"].dropna().empty else 2016
            default_yom = max(MIN_YOM, min(REFERENCE_YEAR, default_yom))
            yom = st.slider("Year of Manufacture (YOM)", min_value=MIN_YOM, max_value=REFERENCE_YEAR, value=default_yom)

            perf_c1, perf_c2 = st.columns(2)
            with perf_c1:
                default_cc = int(ref_df["Engine (cc)"].median()) if not ref_df["Engine (cc)"].dropna().empty else 1500
                engine_cc = st.number_input(
                    "Engine Capacity (cc)",
                    min_value=200,
                    max_value=6000,
                    value=max(200, min(6000, default_cc)),
                    step=50,
                )
            with perf_c2:
                default_km = int(ref_df["Millage(KM)"].median()) if not ref_df["Millage(KM)"].dropna().empty else 85000
                mileage_km = st.number_input(
                    "Mileage (km)",
                    min_value=0,
                    max_value=1_000_000,
                    value=max(0, default_km),
                    step=5000,
                )

            drv_c1, drv_c2 = st.columns(2)
            with drv_c1:
                gear_options = sorted(df["Gear"].dropna().unique().tolist())
                default_gear = get_mode(ref_df["Gear"], gear_options[0])
                gear = st.selectbox("Transmission", gear_options, index=gear_options.index(default_gear) if default_gear in gear_options else 0)
            with drv_c2:
                fuel_options = sorted(df["Fuel Type"].dropna().unique().tolist())
                default_fuel = get_mode(ref_df["Fuel Type"], fuel_options[0])
                fuel_type = st.selectbox("Fuel Type", fuel_options, index=fuel_options.index(default_fuel) if default_fuel in fuel_options else 0)

            st.markdown('<div class="section-label">Status &amp; Equipment</div>', unsafe_allow_html=True)
            st_c1, st_c2 = st.columns(2)
            with st_c1:
                cond_options = sorted(df["Condition"].dropna().unique().tolist())
                default_cond = "USED" if "USED" in cond_options else cond_options[0]
                condition = st.selectbox("Condition", cond_options, index=cond_options.index(default_cond))
            with st_c2:
                lease_options = sorted(df["Leasing"].dropna().unique().tolist())
                default_lease = "No Leasing" if "No Leasing" in lease_options else lease_options[0]
                leasing = st.selectbox("Leasing Status", lease_options, index=lease_options.index(default_lease))

            eq_c1, eq_c2 = st.columns(2)
            with eq_c1:
                air_cond = st.toggle("Air Condition", value=True)
                power_steering = st.toggle("Power Steering", value=True)
            with eq_c2:
                power_mirror = st.toggle("Power Mirror", value=True)
                power_window = st.toggle("Power Window", value=True)

            st.button("Estimate Market Value", type="primary", use_container_width=True)

    vehicle_age = max(0, REFERENCE_YEAR - int(yom))
    input_row = {
        "Brand": brand,
        "Model": final_model,
        "Engine (cc)": float(engine_cc),
        "Gear": gear,
        "Fuel Type": fuel_type,
        "Millage(KM)": float(mileage_km),
        "Leasing": leasing,
        "Condition": condition,
        "AIR CONDITION": "Available" if air_cond else "Not_Available",
        "POWER STEERING": "Available" if power_steering else "Not_Available",
        "POWER MIRROR": "Available" if power_mirror else "Not_Available",
        "POWER WINDOW": "Available" if power_window else "Not_Available",
        "Vehicle_Age": float(vehicle_age),
    }

    X_input = pd.DataFrame([input_row])[model.feature_names_]
    pred_lakhs = max(0.0, float(model.predict(X_input)[0]))
    pred_lkr = pred_lakhs * 100_000
    pred_millions = pred_lakhs / 10.0

    with right_col:
        st.markdown(
            f"""
            <div class="valuation-card">
                <div class="valuation-label">Estimated Market Valuation &bull; {yom} {brand} {final_model}</div>
                <div class="valuation-main">LKR {pred_lkr:,.0f}</div>
                <div class="valuation-sub">
                    <b>Rs. {pred_lakhs:,.2f} Lakhs</b> &nbsp;&bull;&nbsp; <b>Rs. {pred_millions:,.2f} Million</b>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            f"""
            <div class="chip-row">
                <span class="spec-chip">Age: {vehicle_age} yrs</span>
                <span class="spec-chip">{int(engine_cc):,} cc</span>
                <span class="spec-chip">{int(mileage_km):,} km</span>
                <span class="spec-chip">{gear}</span>
                <span class="spec-chip">{fuel_type}</span>
                <span class="spec-chip">{condition}</span>
                <span class="spec-chip">{leasing}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.container(border=True):
            st.subheader("Valuation Summary")
            m1, m2 = st.columns(2)
            m1.metric("Price in Lakhs", f"Rs. {pred_lakhs:,.2f} L")
            m2.metric("Price in Millions", f"Rs. {pred_millions:,.2f} M")

            m3, m4 = st.columns(2)
            m3.metric("Vehicle Age", f"{vehicle_age} years")
            eq_count = sum([air_cond, power_steering, power_mirror, power_window])
            m4.metric("Comfort Features", f"{eq_count} / 4 included")


if __name__ == "__main__":
    main()
