"""
insights_page.py - Model Evaluation, SHAP Explanations, and Feature Details Page.
"""

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from catboost import Pool

from shared import (
    CUSTOM_CSS,
    DATA_PATH,
    MODEL_PATH,
    load_dataset,
    load_feature_importance,
    load_model,
    prepare_model_features,
)

FEATURE_DESCRIPTIONS = {
    "Brand": ("Categorical", "Vehicle manufacturer (e.g., TOYOTA, SUZUKI, NISSAN, HONDA)"),
    "Model": ("Categorical", "Specific vehicle model/trim name"),
    "Engine (cc)": ("Numerical", "Engine displacement in cubic centimeters (cc)"),
    "Gear": ("Categorical", "Transmission type (Automatic / Manual)"),
    "Fuel Type": ("Categorical", "Fuel system (Petrol / Hybrid / Diesel / Electric)"),
    "Millage(KM)": ("Numerical", "Total odometer reading in kilometres"),
    "Leasing": ("Categorical", "Active lease status (No Leasing / Ongoing Lease)"),
    "Condition": ("Categorical", "Vehicle condition (locked to USED in predictor UI)"),
    "AIR CONDITION": ("Categorical", "Air conditioning availability (Available / Not_Available)"),
    "POWER STEERING": ("Categorical", "Power steering availability (Available / Not_Available)"),
    "POWER MIRROR": ("Categorical", "Power mirror availability (Available / Not_Available)"),
    "POWER WINDOW": ("Categorical", "Power window availability (Available / Not_Available)"),
    "Vehicle_Age": ("Numerical (Engineered)", "Derived as Listing Year - Year of Manufacture (YOM)"),
}

NOTEBOOK_BENCHMARK = pd.DataFrame([
    {"Stage": "Decision Tree Baseline (12,500-row run)", "MAE (Lakhs)": 9.69, "RMSE (Lakhs)": 22.71, "R2 Score": 0.8600},
    {"Stage": "CatBoost Initial (12,500-row run)", "MAE (Lakhs)": 8.44, "RMSE (Lakhs)": 21.88, "R2 Score": 0.8700},
    {"Stage": "CatBoost Grouped Rare Models (12,500-row run)", "MAE (Lakhs)": 8.79, "RMSE (Lakhs)": 22.17, "R2 Score": 0.8600},
    {"Stage": "CatBoost Tuned — Final (12,500-row run)", "MAE (Lakhs)": 7.52, "RMSE (Lakhs)": 20.88, "R2 Score": 0.8782},
])


@st.cache_data
def compute_evaluation_bundle() -> dict:
    """Evaluate the saved CatBoost model across the dataset and compute TreeSHAP."""
    model = load_model()
    df = load_dataset()
    X = prepare_model_features(df, model)
    y = df["Price"].to_numpy(dtype=float)

    full_pool = Pool(X, cat_features=model.get_cat_feature_indices())
    preds = model.predict(full_pool)
    errors = y - preds

    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    medae = float(np.median(np.abs(errors)))
    mape = float(np.mean(np.abs(errors) / np.maximum(y, 1e-6)) * 100.0)
    ss_res = float(np.sum(errors ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

    eval_df = pd.DataFrame({
        "Brand": df["Brand"],
        "Model": df["Model"],
        "YOM": df["YOM"],
        "Actual": y,
        "Predicted": preds,
        "Error": errors,
        "Abs_Error": np.abs(errors),
    })

    # Compute exact TreeSHAP on a deterministic 1,200-row sample for fast, representative global insights
    sample_n = min(1200, len(X))
    rng = np.random.default_rng(42)
    sample_idx = np.sort(rng.choice(len(X), size=sample_n, replace=False))
    X_sample = X.iloc[sample_idx].reset_index(drop=True)
    shap_pool = Pool(X_sample, cat_features=model.get_cat_feature_indices())
    shap_values = model.get_feature_importance(shap_pool, type="ShapValues")[:, :-1]

    mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
    shap_summary_df = pd.DataFrame({
        "Feature": model.feature_names_,
        "Mean |SHAP| (Lakhs)": mean_abs_shap,
    }).sort_values("Mean |SHAP| (Lakhs)", ascending=False)

    # Long-form SHAP table for top 8 features (for impact distribution plot)
    top8_features = shap_summary_df["Feature"].head(8).tolist()
    feat_to_pos = {f: i for i, f in enumerate(model.feature_names_)}
    long_rows = []
    for feat in top8_features:
        pos = feat_to_pos[feat]
        vals = shap_values[:, pos]
        raw_col = X_sample[feat]
        is_num = pd.api.types.is_numeric_dtype(raw_col)
        if is_num:
            col_min, col_max = float(raw_col.min()), float(raw_col.max())
            norm = (raw_col - col_min) / (col_max - col_min) if col_max > col_min else pd.Series(0.5, index=raw_col.index)
        else:
            norm = pd.Series(0.5, index=raw_col.index)
        for i in range(0, len(vals), 2):  # 600 points per feature keeps chart super crisp
            long_rows.append({
                "Feature": feat,
                "SHAP Value (Lakhs)": float(vals[i]),
                "Feature Value": str(raw_col.iloc[i]),
                "Relative Level": float(norm.iloc[i]),
            })
    shap_long_df = pd.DataFrame(long_rows)

    return {
        "metrics": {
            "n_rows": len(df),
            "mae": mae,
            "rmse": rmse,
            "medae": medae,
            "mape": mape,
            "r2": r2,
        },
        "eval_df": eval_df,
        "shap_summary_df": shap_summary_df,
        "shap_long_df": shap_long_df,
        "shap_sample_n": sample_n,
    }


def _group_metrics(g: pd.DataFrame) -> pd.Series:
    err = g["Actual"] - g["Predicted"]
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mape = float(np.mean(np.abs(err) / np.maximum(g["Actual"], 1e-6)) * 100.0)
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((g["Actual"] - g["Actual"].mean()) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if len(g) >= 2 and ss_tot > 0 else np.nan
    return pd.Series({
        "Listings": int(len(g)),
        "MAE (Lakhs)": round(mae, 2),
        "RMSE (Lakhs)": round(rmse, 2),
        "MAPE (%)": round(mape, 2),
        "R2 Score": round(r2, 4) if not np.isnan(r2) else np.nan,
    })


def render_insights_page() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    if not MODEL_PATH.exists() or not DATA_PATH.exists():
        st.error("Missing `models/vehicle_price_model.cbm` or `data/car_price_dataset.csv`.")
        return

    model = load_model()
    df = load_dataset()
    importance_df = load_feature_importance()
    bundle = compute_evaluation_bundle()
    m = bundle["metrics"]
    eval_df = bundle["eval_df"]
    params = model.get_all_params()

    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-badge">Model Diagnostics &amp; Explainability</div>
            <div class="hero-title">Evaluation Details, SHAP Values &amp; Features</div>
            <div class="hero-subtitle">
                Performance metrics, TreeSHAP feature attributions, feature definitions, and CatBoost configuration.
            </div>
            <div class="hero-stats">
                <div class="hero-pill">Model: <b>CatBoostRegressor</b></div>
                <div class="hero-pill">Dataset: <b>{m['n_rows']:,}</b> Listings</div>
                <div class="hero-pill">Features: <b>{len(model.feature_names_)}</b> (10 Cat / 3 Num)</div>
                <div class="hero-pill">Trees: <b>{model.tree_count_}</b> &bull; Depth: <b>{params.get('depth', '-')}</b></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 1. Top KPI Evaluation Metrics (Official Holdout Test Metrics + Full-Dataset Diagnostics)
    st.subheader("1. Saved Model Evaluation Metrics")
    st.caption(
        "Official held-out test-set scores from `Work.ipynb` (Cell 52 & Cell 55, `12,500`-row run; 1 Lakh = LKR 100,000), "
        f"plus live full-dataset fit across all {m['n_rows']:,} rows (`Full-Dataset R² = {m['r2']:.4f}`, `MAE = {m['mae']:.2f} L`, `RMSE = {m['rmse']:.2f} L`, `MAPE = {m['mape']:.1f}%`)."
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Test R² Score", "0.8782")
    k2.metric("Test MAE", "7.52 L", help="Average held-out test error: LKR 752,000")
    k3.metric("Test RMSE", "20.88 L", help="Held-out test RMSE: LKR 2,088,000")
    k4.metric("Best 3-Fold CV RMSE", "14.96 L")
    k5.metric("Full-Dataset R²", f"{m['r2']:.4f}", help="Evaluated live across all rows (training + test)")

    tab_shap, tab_eval, tab_brands, tab_features = st.tabs([
        "SHAP Values & Importance",
        "Actual vs Predicted & Residuals",
        "Brand-Level Performance",
        "Features & Hyperparameters",
    ])

    # 2. SHAP Values & Feature Importance
    with tab_shap:
        shap_sum = bundle["shap_summary_df"]
        shap_long = bundle["shap_long_df"]
        st.caption(
            f"Exact CatBoost **TreeSHAP** values computed across a representative sample of **{bundle['shap_sample_n']:,} vehicles**. "
            "Mean |SHAP| shows the average price shift (in Lakhs LKR) each feature contributes."
        )

        c_left, c_right = st.columns(2, gap="large")
        with c_left:
            shap_bar = (
                alt.Chart(shap_sum)
                .mark_bar(cornerRadiusEnd=5, color="#0f766e")
                .encode(
                    x=alt.X("Mean |SHAP| (Lakhs):Q", title="Mean |SHAP| Impact (Lakhs LKR)"),
                    y=alt.Y("Feature:N", sort="-x", title=None),
                    tooltip=[
                        alt.Tooltip("Feature:N"),
                        alt.Tooltip("Mean |SHAP| (Lakhs):Q", format=".2f", title="Mean |SHAP| (Lakhs)"),
                    ],
                )
                .properties(height=360, title="Global SHAP Feature Impact (Mean |SHAP|)")
            )
            st.altair_chart(shap_bar, use_container_width=True)

        with c_right:
            if importance_df is not None:
                imp_bar = (
                    alt.Chart(importance_df)
                    .mark_bar(cornerRadiusEnd=5, color="#1e293b")
                    .encode(
                        x=alt.X("Importance:Q", title="CatBoost Split Importance (%)"),
                        y=alt.Y("Feature:N", sort="-x", title=None),
                        tooltip=[
                            alt.Tooltip("Feature:N"),
                            alt.Tooltip("Importance:Q", format=".2f", title="Importance (%)"),
                        ],
                    )
                    .properties(height=360, title="CatBoost Built-in Feature Importance (%)")
                )
                st.altair_chart(imp_bar, use_container_width=True)

        st.markdown("#### SHAP Impact Distribution (Top 8 Features)")
        st.caption("Points to the right of `0` increase predicted price; points to the left decrease it. Numeric features are shaded from low (slate) to high (teal).")
        beeswarm = (
            alt.Chart(shap_long)
            .mark_circle(size=32, opacity=0.55)
            .encode(
                x=alt.X("SHAP Value (Lakhs):Q", title="SHAP Value — Impact on Price (Lakhs LKR)"),
                y=alt.Y("Feature:N", sort=shap_sum["Feature"].head(8).tolist(), title=None),
                color=alt.Color(
                    "Relative Level:Q",
                    scale=alt.Scale(range=["#64748b", "#0f766e"]),
                    legend=alt.Legend(title="Feature Level (Low → High)"),
                ),
                tooltip=[
                    alt.Tooltip("Feature:N"),
                    alt.Tooltip("Feature Value:N"),
                    alt.Tooltip("SHAP Value (Lakhs):Q", format="+.2f"),
                ],
            )
            .properties(height=340)
            .interactive()
        )
        zero_rule = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#ef4444", strokeDash=[4, 4]).encode(x="x:Q")
        st.altair_chart(beeswarm + zero_rule, use_container_width=True)

    # 3. Actual vs Predicted & Residuals
    with tab_eval:
        p1, p2 = st.columns(2, gap="large")
        plot_sample = eval_df.sample(n=min(1500, len(eval_df)), random_state=42)
        max_val = float(max(plot_sample["Actual"].max(), plot_sample["Predicted"].max()))

        with p1:
            scatter = (
                alt.Chart(plot_sample)
                .mark_circle(size=45, opacity=0.45, color="#0f766e")
                .encode(
                    x=alt.X("Actual:Q", title="Actual Price (Lakhs LKR)"),
                    y=alt.Y("Predicted:Q", title="Predicted Price (Lakhs LKR)"),
                    tooltip=[
                        "Brand:N",
                        "Model:N",
                        alt.Tooltip("YOM:Q", format="d"),
                        alt.Tooltip("Actual:Q", format=".2f"),
                        alt.Tooltip("Predicted:Q", format=".2f"),
                        alt.Tooltip("Error:Q", format="+.2f"),
                    ],
                )
            )
            diag_df = pd.DataFrame({"x": [0, max_val], "y": [0, max_val]})
            diag = alt.Chart(diag_df).mark_line(color="#ef4444", strokeDash=[5, 5]).encode(x="x:Q", y="y:Q")
            st.altair_chart((scatter + diag).properties(height=360, title="Actual vs Predicted Price (1,500-row sample)").interactive(), use_container_width=True)

        with p2:
            clipped_err = eval_df[eval_df["Error"].between(-60, 60)]
            hist = (
                alt.Chart(clipped_err)
                .mark_bar(color="#334155", opacity=0.85)
                .encode(
                    x=alt.X("Error:Q", bin=alt.Bin(maxbins=40), title="Residual Error: Actual - Predicted (Lakhs)"),
                    y=alt.Y("count()", title="Vehicle Count"),
                )
                .properties(height=360, title="Residual Error Distribution (±60 Lakhs window)")
            )
            st.altair_chart(hist, use_container_width=True)

        st.markdown("#### Notebook Model Progression Benchmark (from `Work.ipynb` tuning experiments)")
        st.dataframe(NOTEBOOK_BENCHMARK, use_container_width=True, hide_index=True)

    # 4. Brand-Level Performance
    with tab_brands:
        dominant_brands = {"TOYOTA", "SUZUKI", "NISSAN", "HONDA"}
        eval_df_grp = eval_df.assign(
            Brand_Group=np.where(
                eval_df["Brand"].isin(dominant_brands),
                "Top 4 Dominant (TOYOTA, SUZUKI, NISSAN, HONDA)",
                "Other Brands",
            )
        )
        grp_summary = eval_df_grp.groupby("Brand_Group").apply(_group_metrics, include_groups=False).reset_index()
        st.markdown("#### Dominant Top-4 vs. Remaining Brands")
        st.dataframe(grp_summary, use_container_width=True, hide_index=True)

        top15 = eval_df["Brand"].value_counts().head(15).index
        brand_table = (
            eval_df[eval_df["Brand"].isin(top15)]
            .groupby("Brand")
            .apply(_group_metrics, include_groups=False)
            .reset_index()
            .sort_values("Listings", ascending=False)
        )
        st.markdown("#### Top 15 Brands Accuracy Breakdown")
        st.dataframe(brand_table, use_container_width=True, hide_index=True)

    # 5. Features & Model Hyperparameters
    with tab_features:
        f_col, h_col = st.columns([1.45, 1.0], gap="large")
        with f_col:
            st.markdown("#### Model Input Features (13)")
            feat_rows = []
            imp_map = (
                dict(zip(importance_df["Feature"], importance_df["Importance"]))
                if importance_df is not None
                else {}
            )
            X_all = prepare_model_features(df, model)
            for fname in model.feature_names_:
                ftype, fdesc = FEATURE_DESCRIPTIONS.get(fname, ("Feature", ""))
                series = X_all[fname]
                if pd.api.types.is_numeric_dtype(series):
                    summary = f"{series.min():,.0f} – {series.max():,.0f}"
                else:
                    summary = f"{series.nunique():,} unique values"
                feat_rows.append({
                    "Feature": fname,
                    "Type": ftype,
                    "Range / Cardinality": summary,
                    "Importance (%)": round(float(imp_map.get(fname, 0.0)), 2),
                    "Description": fdesc,
                })
            st.dataframe(pd.DataFrame(feat_rows), use_container_width=True, hide_index=True)

            st.info(
                "**Excluded CSV Columns:** `Unnamed: 0` (row index), `Town` (location excluded from model), "
                "`Date` (used only to compute `Vehicle_Age = Date.year - YOM`, then dropped), "
                "`YOM` (replaced by `Vehicle_Age`), and `Price` (target in Lakhs LKR)."
            )

        with h_col:
            st.markdown("#### CatBoost Hyperparameters & Training Setup")
            hp_rows = [
                {"Parameter": "Algorithm", "Value": "CatBoostRegressor"},
                {"Parameter": "Tuning Method", "Value": "RandomizedSearchCV (15 iter, 3-fold CV)"},
                {"Parameter": "Loss / Eval Metric", "Value": f"{params.get('loss_function')} / {params.get('eval_metric')}"},
                {"Parameter": "Iterations (Trees)", "Value": str(model.tree_count_)},
                {"Parameter": "Tree Depth", "Value": str(params.get("depth"))},
                {"Parameter": "Learning Rate", "Value": f"{float(params.get('learning_rate', 0)):.4f}"},
                {"Parameter": "L2 Leaf Regularization", "Value": str(params.get("l2_leaf_reg"))},
                {"Parameter": "Random Strength", "Value": str(params.get("random_strength"))},
                {"Parameter": "Bootstrap Type", "Value": str(params.get("bootstrap_type"))},
                {"Parameter": "Random Seed", "Value": str(params.get("random_seed"))},
            ]
            st.dataframe(pd.DataFrame(hp_rows), use_container_width=True, hide_index=True)
