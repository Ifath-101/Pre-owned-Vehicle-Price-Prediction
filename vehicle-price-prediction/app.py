"""
app.py - Sri Lankan Used Vehicle Price Prediction Frontend (Streamlit)

Loads the trained CatBoost model (models/vehicle_price_model.cbm) and dataset
(data/car_price_dataset.csv) to provide an interactive price estimator with
market comparisons and feature-importance insights.
"""

from pathlib import Path
import pandas as pd
import streamlit as st
from catboost import CatBoostRegressor

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "vehicle_price_model.cbm"
IMPORTANCE_PATH = BASE_DIR / "models" / "feature_importance.csv"
DATA_PATH = BASE_DIR / "data" / "car_price_dataset.csv"
REFERENCE_YEAR = 2025  # Matches the latest listing year in car_price_dataset.csv

st.set_page_config(
    page_title="Sri Lankan Vehicle Price Predictor",
    page_icon="🚗",
    layout="wide",
)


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


@st.cache_data
def load_feature_importance() -> pd.DataFrame | None:
    if IMPORTANCE_PATH.exists():
        return pd.read_csv(IMPORTANCE_PATH).sort_values("Importance", ascending=True)
    return None


def get_mode(series: pd.Series, default: str) -> str:
    clean = series.dropna()
    return str(clean.mode().iloc[0]) if not clean.empty else default


def main() -> None:
    st.title("Sri Lankan Used Vehicle Price Predictor")
    st.caption("Powered by CatBoost trained on real Sri Lankan vehicle listings (`car_price_dataset.csv`).")

    if not MODEL_PATH.exists() or not DATA_PATH.exists():
        st.error("Required model or dataset file is missing. Check `models/vehicle_price_model.cbm` and `data/car_price_dataset.csv`.")
        return

    model = load_model()
    df = load_dataset()
    importance_df = load_feature_importance()

    brands = sorted(df["Brand"].dropna().unique().tolist())
    default_brand_idx = brands.index("TOYOTA") if "TOYOTA" in brands else 0

    st.subheader("1. Enter Vehicle Details")
    col1, col2 = st.columns(2, gap="large")

    with col1:
        brand = st.selectbox("Brand", brands, index=default_brand_idx)
        brand_df = df[df["Brand"] == brand]
        models_for_brand = sorted(brand_df["Model"].dropna().unique().tolist())
        selected_model = st.selectbox("Model", models_for_brand)

        custom_model = st.text_input(
            "Or enter a custom model name (optional)",
            value="",
            placeholder="Leave blank to use selected model above",
        ).strip()
        final_model = custom_model if custom_model else selected_model

        model_df = brand_df[brand_df["Model"] == selected_model]
        ref_df = model_df if not model_df.empty else brand_df

        min_yom = int(df["YOM"].min())
        default_yom = int(ref_df["YOM"].median()) if not ref_df["YOM"].dropna().empty else 2016
        default_yom = max(min_yom, min(REFERENCE_YEAR, default_yom))
        yom = st.slider("Year of Manufacture (YOM)", min_value=min_yom, max_value=REFERENCE_YEAR, value=default_yom)

        default_cc = int(ref_df["Engine (cc)"].median()) if not ref_df["Engine (cc)"].dropna().empty else 1500
        engine_cc = st.number_input(
            "Engine Capacity (cc)",
            min_value=200,
            max_value=6000,
            value=max(200, min(6000, default_cc)),
            step=50,
        )

        default_km = int(ref_df["Millage(KM)"].median()) if not ref_df["Millage(KM)"].dropna().empty else 85000
        mileage_km = st.number_input(
            "Mileage (km)",
            min_value=0,
            max_value=1_000_000,
            value=max(0, default_km),
            step=5000,
        )

    with col2:
        gear_options = sorted(df["Gear"].dropna().unique().tolist())
        default_gear = get_mode(ref_df["Gear"], gear_options[0])
        gear = st.selectbox("Transmission (Gear)", gear_options, index=gear_options.index(default_gear) if default_gear in gear_options else 0)

        fuel_options = sorted(df["Fuel Type"].dropna().unique().tolist())
        default_fuel = get_mode(ref_df["Fuel Type"], fuel_options[0])
        fuel_type = st.selectbox("Fuel Type", fuel_options, index=fuel_options.index(default_fuel) if default_fuel in fuel_options else 0)

        cond_options = sorted(df["Condition"].dropna().unique().tolist())
        default_cond = "USED" if "USED" in cond_options else cond_options[0]
        condition = st.selectbox("Condition", cond_options, index=cond_options.index(default_cond))

        lease_options = sorted(df["Leasing"].dropna().unique().tolist())
        default_lease = "No Leasing" if "No Leasing" in lease_options else lease_options[0]
        leasing = st.selectbox("Leasing Status", lease_options, index=lease_options.index(default_lease))

        st.markdown("**Equipment & Features**")
        feat_c1, feat_c2 = st.columns(2)
        with feat_c1:
            air_cond = st.checkbox("Air Condition", value=True)
            power_steering = st.checkbox("Power Steering", value=True)
        with feat_c2:
            power_mirror = st.checkbox("Power Mirror", value=True)
            power_window = st.checkbox("Power Window", value=True)

    if st.button("Predict Vehicle Price", type="primary", use_container_width=True):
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
        pred_lakhs = float(model.predict(X_input)[0])
        pred_lakhs = max(0.0, pred_lakhs)
        pred_lkr = pred_lakhs * 100_000
        pred_millions = pred_lakhs / 10.0

        st.divider()
        st.subheader("2. Estimated Market Price")

        m1, m2, m3 = st.columns(3)
        m1.metric("Estimated Price (Lakhs)", f"Rs. {pred_lakhs:,.2f} Lakhs")
        m2.metric("Estimated Price (LKR)", f"LKR {pred_lkr:,.0f}")
        m3.metric("Estimated Price (Millions)", f"Rs. {pred_millions:,.2f} M")

        st.info(
            f"**Summary:** {yom} {brand} {final_model} ({int(engine_cc):,} cc, {gear}, {fuel_type}, "
            f"{int(mileage_km):,} km, {condition}, {leasing}) — Vehicle Age: {vehicle_age} years."
        )

        # Market comparison against similar vehicles in the dataset
        peers = df[(df["Brand"] == brand) & (df["Model"].str.lower() == final_model.lower())]
        if peers.empty:
            peers = df[df["Brand"] == brand]
            peer_label = f"{brand} vehicles in dataset"
        else:
            peer_label = f"{brand} {final_model} listings in dataset"

        if not peers.empty:
            st.subheader(f"3. Market Context ({peer_label})")
            p_min, p_med, p_max = peers["Price"].min(), peers["Price"].median(), peers["Price"].max()
            c_min, c_med, c_max, c_cnt = st.columns(4)
            c_min.metric("Dataset Min", f"{p_min:,.2f} Lakhs")
            c_med.metric("Dataset Median", f"{p_med:,.2f} Lakhs")
            c_max.metric("Dataset Max", f"{p_max:,.2f} Lakhs")
            c_cnt.metric("Matching Listings", f"{len(peers)}")

            closest = peers.assign(_year_diff=(peers["YOM"] - yom).abs()).sort_values(["_year_diff", "Price"])
            display_cols = ["Brand", "Model", "YOM", "Engine (cc)", "Gear", "Fuel Type", "Millage(KM)", "Town", "Price"]
            st.dataframe(
                closest[display_cols].head(8).rename(columns={"Price": "Price (Lakhs)"}),
                use_container_width=True,
                hide_index=True,
            )

    if importance_df is not None:
        with st.expander("Model Feature Importance (CatBoost)"):
            st.bar_chart(importance_df.set_index("Feature")["Importance"])


if __name__ == "__main__":
    main()
