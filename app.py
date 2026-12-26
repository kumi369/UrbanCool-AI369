import os
import json
import joblib
import sqlite3
from datetime import datetime
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import plotly.express as px

st.set_page_config(page_title="UrbanCool AI | Uttarakhand UHI & Green Advisor", page_icon="🌿", layout="wide")

DB_PATH = "urbancool_history.db"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            tab_source TEXT,
            district TEXT,
            city TEXT,
            model_used TEXT,
            predicted_lst REAL,
            heat_zone TEXT,
            notes TEXT
        )
    """)
    conn.commit()
    conn.close()

def log_record(tab_source, district, city, model_used, predicted_lst, heat_zone, notes=""):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    c.execute(
        "INSERT INTO history (timestamp, tab_source, district, city, model_used, predicted_lst, heat_zone, notes) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (ts, tab_source, district, city, model_used, float(predicted_lst), heat_zone, notes)
    )
    conn.commit()
    conn.close()

init_db()

@st.cache_data
def load_nasa_data():
    return pd.read_csv("data/uttarakhand_uhi.csv")

@st.cache_resource
def load_all_models():
    models = {
        "CatBoost Regressor (Best R² = 0.856)": joblib.load("models/catboost_regressor.pkl"),
        "LightGBM Regressor (R² = 0.849)": joblib.load("models/lightgbm_regressor.pkl"),
        "XGBoost Regressor (R² = 0.848)": joblib.load("models/xgboost_regressor.pkl"),
        "Random Forest Regressor (R² = 0.838)": joblib.load("models/random_forest_regressor.pkl"),
        "XGBoost Classifier (79.8% Acc)": joblib.load("models/xgboost_classifier.pkl"),
        "Random Forest Classifier (79.5% Acc)": joblib.load("models/random_forest_classifier.pkl"),
        "Support Vector Machine (SVM)": joblib.load("models/support_vector_machine_svm.pkl"),
        "best_regressor": joblib.load("models/best_regressor.pkl"),
        "zone_encoder": joblib.load("models/zone_encoder.pkl")
    }
    with open("models/benchmarks.json") as f:
        benchmarks = json.load(f)
    return models, benchmarks

df_nasa = load_nasa_data()
models, benchmarks = load_all_models()
FEATURES = ["lat", "lon", "elevation", "ndvi", "evi", "month", "doy"]
DISTRICTS = sorted(df_nasa["district"].unique().tolist())

def get_city_baseline(city_name):
    sub = df_nasa[(df_nasa["city"] == city_name) & (df_nasa["zone_type"] == "Core")]
    if len(sub) == 0:
        sub = df_nasa[df_nasa["city"] == city_name]
    rural = df_nasa[(df_nasa["city"] == city_name) & (df_nasa["zone_type"] == "RuralBuffer")]
    rural_temp = float(rural["lst_celsius"].mean()) if len(rural) > 0 else float(sub["lst_celsius"].min())
    return {
        "lat": float(sub["lat"].mean()),
        "lon": float(sub["lon"].mean()),
        "elevation": float(sub["elevation"].mean()),
        "ndvi": float(sub["ndvi"].mean()),
        "evi": float(sub["evi"].mean()),
        "obs_lst": float(sub["lst_celsius"].mean()),
        "rural_lst": rural_temp
    }

def temp_to_zone(temp):
    if temp >= 38.0:
        return "Extreme Heat"
    elif temp >= 32.0:
        return "High Heat"
    elif temp >= 25.0:
        return "Moderate"
    else:
        return "Cool"

st.title("🌿 UrbanCool AI — Uttarakhand Urban Heat Island & Green Advisor")
st.markdown(f"**100% Offline Geospatial ML & Explainable AI** trained on **{len(df_nasa):,} real NASA MODIS & SRTM observations** across all **13 Districts & 45 Cities** of Uttarakhand.")

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "🌡️ Predict UHI", "🔥 Heat Zones", "🌳 Green Advisor",
    "🗺️ Uttarakhand Map", "📊 Model & SHAP", "🗂️ History",
])

with tab1:
    st.header("🌡️ Land Surface Temperature (LST) & UHI Predictor")
    c1, c2, c3 = st.columns(3)
    with c1:
        t1_dist = st.selectbox("📍 Select District (13 Districts):", DISTRICTS, key="t1_dist")
    with c2:
        cities_in_dist = sorted(df_nasa[df_nasa["district"] == t1_dist]["city"].unique().tolist())
        t1_city = st.selectbox("🏙️ Select City / Town:", cities_in_dist, key="t1_city")
    with c3:
        reg_choice = st.selectbox("🧠 Regression Model:", [
            "CatBoost Regressor (Best R² = 0.856)", "LightGBM Regressor (R² = 0.849)",
            "XGBoost Regressor (R² = 0.848)", "Random Forest Regressor (R² = 0.838)"
        ])

    base = get_city_baseline(t1_city)
    s1, s2, s3, s4 = st.columns(4)
    with s1:
        ndvi_in = st.slider("🌿 NDVI (Greenery Index)", -0.10, 0.90, round(base["ndvi"], 3), 0.01, key=f"ndvi_{t1_city}")
    with s2:
        evi_in = st.slider("🌳 EVI (Canopy Density)", -0.10, 0.85, round(base["evi"], 3), 0.01, key=f"evi_{t1_city}")
    with s3:
        elev_in = st.number_input("⛰️ SRTM Elevation (m)", 150.0, 3500.0, round(base["elevation"], 1), 25.0, key=f"elev_{t1_city}")
    with s4:
        month_in = st.selectbox("📅 Summer Month:", [3, 4, 5, 6], index=2, format_func=lambda m: {3: "March", 4: "April", 5: "May (Peak)", 6: "June"}[m])

    doy_map = {3: 75, 4: 105, 5: 135, 6: 165}
    input_df = pd.DataFrame([[base["lat"], base["lon"], elev_in, ndvi_in, evi_in, month_in, doy_map[month_in]]], columns=FEATURES)

    if st.button("🔍 Predict Surface Temperature", type="primary"):
        model_obj = models[reg_choice]
        pred_lst = round(float(model_obj.predict(input_df)[0]), 2)
        uhi_diff = round(pred_lst - base["rural_lst"], 2)
        zone_lbl = temp_to_zone(pred_lst)
        log_record("Predict UHI", t1_dist, t1_city, reg_choice.split(" (")[0], pred_lst, zone_lbl, f"NDVI={ndvi_in}, Elev={elev_in}m")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Predicted LST", f"{pred_lst} °C", f"{uhi_diff:+.2f} °C vs Rural")
        m2.metric("Rural Buffer Baseline", f"{base['rural_lst']:.2f} °C", "NASA Reference")
        m3.metric("Thermal Risk Zone", zone_lbl)
        m4.metric("NASA Historical Mean", f"{base['obs_lst']:.2f} °C", f"Elev: {int(elev_in)}m")
        st.success(f"✅ Logged prediction for **{t1_city} ({t1_dist})** to local SQLite History database!")

with tab2:
    st.header("🔥 Thermal Risk & Heat Zone Classification")
    z1, z2, z3 = st.columns(3)
    with z1:
        z_dist = st.selectbox("📍 District:", DISTRICTS, key="t2_dist")
    with z2:
        z_cities = sorted(df_nasa[df_nasa["district"] == z_dist]["city"].unique().tolist())
        z_city = st.selectbox("🏙️ City:", z_cities, key="t2_city")
    with z3:
        clf_choice = st.selectbox("🧠 Classification Model:", [
            "XGBoost Classifier (79.8% Acc)", "Random Forest Classifier (79.5% Acc)", "Support Vector Machine (SVM)"
        ])

    z_month = st.radio("📅 Evaluation Season:", [3, 4, 5, 6], index=2, horizontal=True, format_func=lambda m: {3: "March", 4: "April", 5: "May (Peak Heat)", 6: "June"}[m])

    if st.button("🚨 Classify Heat Risk Zone", type="primary"):
        z_base = get_city_baseline(z_city)
        z_input = pd.DataFrame([[z_base["lat"], z_base["lon"], z_base["elevation"], z_base["ndvi"], z_base["evi"], z_month, doy_map[z_month]]], columns=FEATURES)
        clf_obj = models[clf_choice]
        le = models["zone_encoder"]
        pred_idx = clf_obj.predict(z_input)[0]
        pred_zone = le.inverse_transform([pred_idx])[0]
        probs = clf_obj.predict_proba(z_input)[0]

        est_t = round(float(models["best_regressor"].predict(z_input)[0]), 2)
        log_record("Heat Zones", z_dist, z_city, clf_choice.split(" (")[0], est_t, pred_zone, f"Month={z_month}")

        color_map = {"Extreme Heat": "error", "High Heat": "warning", "Moderate": "info", "Cool": "success"}
        getattr(st, color_map.get(pred_zone, "info"))(f"### Detected Risk Level for {z_city}, {z_dist}: **{pred_zone.upper()}** (Est. LST: {est_t}°C)")

        prob_df = pd.DataFrame({"Heat Zone": le.classes_, "Probability (%)": np.round(probs * 100, 2)}).sort_values("Probability (%)", ascending=True)
        fig_prob, ax_p = plt.subplots(figsize=(7, 2.8))
        zone_palette = {"Cool": "#2ecc71", "Moderate": "#3498db", "High Heat": "#f39c12", "Extreme Heat": "#e74c3c"}
        bar_colors = [zone_palette.get(z, "#3498db") for z in prob_df["Heat Zone"]]
        bars = ax_p.barh(prob_df["Heat Zone"], prob_df["Probability (%)"], color=bar_colors)
        ax_p.set_xlim(0, 105)
        ax_p.set_xlabel("Confidence Probability (%)")
        ax_p.set_title(f"{clf_choice.split(' (')[0]} — Zone Probability Distribution")
        for b in bars:
            ax_p.text(b.get_width() + 1.5, b.get_y() + b.get_height()/2, f"{b.get_width():.1f}%", va="center", fontsize=9)
        st.pyplot(fig_prob)
with tab3:
    st.header("🌳 Counterfactual Tree-Planting & Green Advisor")
    st.write("Uses our trained **CatBoost Regressor** to simulate how increasing urban vegetation (**NDVI & EVI**) cools down city hotspots.")

    adv_c1, adv_c2 = st.columns([1.1, 1.2])
    with adv_c1:
        st.subheader("🎛️ What-If Intervention Controls")
        adv_dist = st.selectbox("📍 Target District:", DISTRICTS, key="t3_dist")
        adv_cities = sorted(df_nasa[df_nasa["district"] == adv_dist]["city"].unique().tolist())
        adv_city = st.selectbox("🏙️ Target City:", adv_cities, key="t3_city")
        canopy_boost = st.slider("🌳 Urban Tree Canopy Boost (+NDVI / +EVI)", 0.05, 0.45, 0.20, 0.05)

    with adv_c2:
        st.subheader("❄️ Real ML Counterfactual Cooling Output")
        a_base = get_city_baseline(adv_city)
        best_reg = models["best_regressor"]

        before_df = pd.DataFrame([[a_base["lat"], a_base["lon"], a_base["elevation"], a_base["ndvi"], a_base["evi"], 5, 135]], columns=FEATURES)
        new_ndvi = min(0.88, a_base["ndvi"] + canopy_boost)
        new_evi = min(0.80, a_base["evi"] + (canopy_boost * 0.85))
        after_df = pd.DataFrame([[a_base["lat"], a_base["lon"], a_base["elevation"], new_ndvi, new_evi, 5, 135]], columns=FEATURES)

        t_before = round(float(best_reg.predict(before_df)[0]), 2)
        t_after = round(float(best_reg.predict(after_df)[0]), 2)
        t_drop = round(t_before - t_after, 2)

        mc1, mc2, mc3 = st.columns(3)
        mc1.metric("Before Greening (May)", f"{t_before} °C", f"NDVI: {a_base['ndvi']:.2f}")
        mc2.metric("After Tree Planting", f"{t_after} °C", f"NDVI: {new_ndvi:.2f}")
        mc3.metric("Predicted Cooling", f"{-t_drop:+.2f} °C", "CatBoost Inference")

        if st.button("💾 Save Green Intervention Plan"):
            log_record("Green Advisor", adv_dist, adv_city, "CatBoost Counterfactual", t_after, temp_to_zone(t_after), f"+{canopy_boost:.2f} NDVI -> Drop {t_drop}°C")
            st.success("Intervention plan logged to History!")

    st.divider()
    st.subheader("🚨 Priority Action Ranking: Top 10 Hottest Uttarakhand Cities Needing Tree Cover")
    core_summary = df_nasa[df_nasa["zone_type"] == "Core"].groupby(["district", "city"], as_index=False).agg(
        Elevation_m=("elevation", "mean"),
        Current_NDVI=("ndvi", "mean"),
        Peak_Summer_LST=("lst_celsius", lambda x: np.percentile(x, 85)),
        Mean_UHI_Intensity=("uhi_intensity", "mean")
    ).sort_values("Peak_Summer_LST", ascending=False).head(10).round(2)
    st.dataframe(core_summary, use_container_width=True, hide_index=True)

with tab4:
    st.header("🗺️ Uttarakhand 13-District Thermal Hotspot Map & Satellite Trends")
    city_map_df = df_nasa[df_nasa["zone_type"] == "Core"].groupby(["district", "city", "lat", "lon"], as_index=False).agg(
        Mean_LST_C=("lst_celsius", "mean"),
        Mean_NDVI=("ndvi", "mean"),
        Elevation_m=("elevation", "mean")
    ).round(2)

    fig_map = px.scatter(
        city_map_df, x="lon", y="lat", color="Mean_LST_C", size="Mean_LST_C",
        text="city", hover_name="city", hover_data=["district", "Elevation_m", "Mean_NDVI", "Mean_LST_C"],
        color_continuous_scale="YlOrRd", height=520,
        labels={"lon": "Longitude (°E)", "lat": "Latitude (°N)", "Mean_LST_C": "Mean LST (°C)"},
        title="Uttarakhand 45 Cities — Offline Geospatial Thermal Distribution (NASA MODIS)"
    )
    fig_map.update_traces(textposition="top center", textfont_size=8.5)
    fig_map.update_layout(plot_bgcolor="#f4f6f9", xaxis=dict(showgrid=True, gridcolor="#dce1e7"), yaxis=dict(showgrid=True, gridcolor="#dce1e7"))
    st.plotly_chart(fig_map, use_container_width=True)


    st.subheader("📈 NASA MODIS Multi-Year Summer Temperature Trend (2020 – 2026)")
    df_nasa["Terrain"] = np.where(df_nasa["elevation"] >= 1000, "Hills (>=1000m)", "Plains & Valleys (<1000m)")
    trend_df = df_nasa.groupby(["year", "Terrain"], as_index=False)["lst_celsius"].mean().round(2)
    fig_trend = px.line(trend_df, x="year", y="lst_celsius", color="Terrain", markers=True,
                        labels={"year": "Year", "lst_celsius": "Mean Land Surface Temp (°C)"},
                        title="Plains vs Hills Mean LST Trajectory (Official NASA Observations)")
    st.plotly_chart(fig_trend, use_container_width=True)

with tab5:
    st.header("📊 Industry Model Benchmarks & SHAP Explainable AI")
    col_b1, col_b2 = st.columns(2)
    with col_b1:
        st.subheader("1️⃣ Regression Models (LST °C Prediction)")
        reg_df = pd.DataFrame(benchmarks["regression"]).T.reset_index().rename(columns={"index": "Model"})
        st.dataframe(reg_df, use_container_width=True, hide_index=True)

        fig_r, ax_r = plt.subplots(figsize=(6, 3.2))
        colors_r = ["#2ecc71" if m == benchmarks["best_regressor"] else "#3498db" for m in reg_df["Model"]]
        bars_r = ax_r.bar(reg_df["Model"], reg_df["R2"], color=colors_r)
        ax_r.set_ylim(0.75, 0.90)
        ax_r.set_ylabel("City-Wise GroupKFold R²")
        ax_r.set_title("Regression R² Comparison (Winner Highlighted)")
        plt.xticks(rotation=15, ha="right", fontsize=8.5)
        for b in bars_r:
            ax_r.text(b.get_x() + b.get_width()/2, b.get_height() + 0.003, f"{b.get_height():.4f}", ha="center", fontsize=8.5)
        st.pyplot(fig_r)

    with col_b2:
        st.subheader("2️⃣ Classification Models (Heat Zone Risk)")
        clf_df = pd.DataFrame(benchmarks["classification"]).T.reset_index().rename(columns={"index": "Model"})
        st.dataframe(clf_df, use_container_width=True, hide_index=True)

        fig_c, ax_c = plt.subplots(figsize=(6, 3.2))
        bars_c = ax_c.bar(clf_df["Model"], clf_df["Accuracy"], color=["#e67e22", "#9b59b6", "#1abc9c"])
        ax_c.set_ylim(60, 90)
        ax_c.set_ylabel("GroupKFold Accuracy (%)")
        ax_c.set_title("Heat Zone Classification Accuracy (%)")
        plt.xticks(rotation=15, ha="right", fontsize=8.5)
        for b in bars_c:
            ax_c.text(b.get_x() + b.get_width()/2, b.get_height() + 0.5, f"{b.get_height():.1f}%", ha="center", fontsize=8.5)
        st.pyplot(fig_c)

    st.divider()
    st.subheader("🔍 SHAP (SHapley Additive exPlanations) — Global Feature Impact (°C)")
    shap_dict = benchmarks["shap_importance"]
    shap_df = pd.DataFrame(list(shap_dict.items()), columns=["Feature", "Mean_SHAP_Impact_C"]).sort_values("Mean_SHAP_Impact_C", ascending=True)
    fig_s, ax_s = plt.subplots(figsize=(8, 3.2))
    bars_s = ax_s.barh(shap_df["Feature"], shap_df["Mean_SHAP_Impact_C"], color="#e74c3c")
    ax_s.set_xlabel("Mean |SHAP Value| — Average Temperature Impact (°C)")
    ax_s.set_title("What Drives Land Surface Temperature in Uttarakhand? (CatBoost + SHAP)")
    for b in bars_s:
        ax_s.text(b.get_width() + 0.05, b.get_y() + b.get_height()/2, f"{b.get_width():.3f} °C", va="center", fontsize=9)
    st.pyplot(fig_s)

with tab6:
    st.header("🗂️ SQLite Prediction History & Analytics")
    conn = sqlite3.connect(DB_PATH)
    df_hist = pd.read_sql_query("SELECT * FROM history ORDER BY id DESC", conn)
    conn.close()

    if len(df_hist) == 0:
        st.info("No predictions logged yet. Run a prediction in **Predict UHI**, **Heat Zones**, or **Green Advisor** to see live analytics here!")
    else:
        hm1, hm2, hm3 = st.columns(3)
        hm1.metric("Total Logged Records", len(df_hist))
        hm2.metric("Most Checked District", df_hist["district"].mode()[0])
        hm3.metric("Mean Predicted LST", f"{df_hist['predicted_lst'].mean():.2f} °C")

        dist_filter = st.selectbox("Filter by District:", ["All"] + sorted(df_hist["district"].unique().tolist()))
        view_df = df_hist if dist_filter == "All" else df_hist[df_hist["district"] == dist_filter]
        st.dataframe(view_df, use_container_width=True, hide_index=True)

        hc1, hc2 = st.columns(2)
        with hc1:
            csv_bytes = view_df.to_csv(index=False).encode("utf-8")
            st.download_button("📥 Download CSV Report", csv_bytes, "urbancool_history.csv", "text/csv")
        with hc2:
            if st.button("🗑️ Clear All History"):
                conn = sqlite3.connect(DB_PATH)
                conn.execute("DELETE FROM history")
                conn.commit()
                conn.close()
                st.rerun()

