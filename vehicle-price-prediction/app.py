"""
app.py - Sri Lankan Used Vehicle Price Prediction Frontend (Streamlit)

Multi-page Streamlit application:
1. Price Predictor: Interactive valuation form with live LKR/Lakhs/Millions estimate
   and per-vehicle TreeSHAP breakdown.
2. Model Evaluation & SHAP: Model metrics, TreeSHAP global & distribution plots,
   residual diagnostics, brand-level accuracy, feature schema, and hyperparameters.
"""

import altair as alt
import pandas as pd
import streamlit as st

from insights_page import render_insights_page
from shared import (
    CUSTOM_CSS,
    DATA_PATH,
    MAX_YOM,
    MIN_YOM,
    MODEL_PATH,
    REFERENCE_YEAR,
    TRAINING_LISTINGS,
    compute_single_shap,
    load_dataset,
    load_model,
)

st.set_page_config(
    page_title="AutoValuate LK | Vehicle Price Predictor",
    page_icon="🚘",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def get_mode(series: pd.Series, default: str) -> str:
    clean = series.dropna()
    return str(clean.mode().iloc[0]) if not clean.empty else default


def render_predictor_page() -> None:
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
                <div class="hero-pill"><b>{TRAINING_LISTINGS:,}</b> Training Listings</div>
                <div class="hero-pill"><b>{df['Brand'].nunique()}</b> Brands</div>
                <div class="hero-pill"><b>{df['Model'].nunique():,}</b> Models</div>
                <div class="hero-pill">Years: <b>{MIN_YOM} &ndash; {MAX_YOM}</b></div>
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
            default_yom = max(MIN_YOM, min(MAX_YOM, default_yom))
            yom = st.slider("Year of Manufacture (YOM)", min_value=MIN_YOM, max_value=MAX_YOM, value=default_yom)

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

            st.markdown('<div class="section-label">Leasing &amp; Equipment</div>', unsafe_allow_html=True)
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
        "Condition": "USED",  # App predicts exclusively for used vehicles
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

        with st.expander("SHAP Explanation for This Prediction"):
            shap_df, base_val = compute_single_shap(input_row)
            st.caption(
                f"Base market expectation: **Rs. {base_val:,.2f} Lakhs** → "
                f"Net feature adjustments lead to **Rs. {pred_lakhs:,.2f} Lakhs**."
            )
            top_shap = shap_df.head(8).copy()
            top_shap["Direction"] = top_shap["SHAP (Lakhs)"].apply(lambda v: "Increases Price" if v >= 0 else "Decreases Price")
            shap_chart = (
                alt.Chart(top_shap)
                .mark_bar(cornerRadiusEnd=4)
                .encode(
                    x=alt.X("SHAP (Lakhs):Q", title="Price Contribution (Lakhs LKR)"),
                    y=alt.Y("Feature:N", sort="-x", title=None),
                    color=alt.Color(
                        "Direction:N",
                        scale=alt.Scale(domain=["Increases Price", "Decreases Price"], range=["#0f766e", "#dc2626"]),
                        legend=None,
                    ),
                    tooltip=[
                        alt.Tooltip("Feature:N"),
                        alt.Tooltip("Value:N"),
                        alt.Tooltip("SHAP (Lakhs):Q", format="+.2f"),
                    ],
                )
                .properties(height=250)
            )
            st.altair_chart(shap_chart, use_container_width=True)


def main() -> None:
    predictor_page = st.Page(render_predictor_page, title="Price Predictor", icon="🚘", default=True)
    insights_page = st.Page(render_insights_page, title="Model Evaluation & SHAP", icon="📊")
    nav = st.navigation([predictor_page, insights_page], position="top")
    nav.run()


if __name__ == "__main__":
    main()
