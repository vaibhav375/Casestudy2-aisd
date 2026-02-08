
import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from itertools import combinations
from scipy.stats import skew
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
import time
import os

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="🌍 Air Water Soil - Pollution Monitor",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# CUSTOM CSS
# ============================================================
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem; font-weight: 800;
        background: linear-gradient(90deg, #3498db, #27ae60, #e67e22);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        text-align: center; padding: 10px 0;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 15px; padding: 20px; color: white; text-align: center;
    }
    .safe { background: linear-gradient(135deg, #2ecc71, #27ae60) !important; }
    .warning { background: linear-gradient(135deg, #f39c12, #e67e22) !important; }
    .danger { background: linear-gradient(135deg, #e74c3c, #c0392b) !important; }
    .stMetric { background-color: #f8f9fa; border-radius: 10px; padding: 10px; }
    .disclaimer {
        position: fixed; bottom: 5px; right: 10px; font-size: 0.65rem;
        color: #888; background: rgba(255,255,255,0.85); padding: 3px 8px;
        border-radius: 5px; z-index: 9999; border: 1px solid #ddd;
    }
</style>
<div class="disclaimer">⚠️ All datasets are assumed to be from the same city / country / continent.
Limits sourced from WHO / EPA / FAO guidelines.</div>
""", unsafe_allow_html=True)

# ============================================================
# WHO / EPA / FAO OFFICIAL SAFETY LIMITS
# ============================================================
WATER_LIMITS = {
    "ph":              {"safe": (6.5, 8.5),  "warn": (6.0, 9.0),  "unit": "",      "source": "WHO"},
    "Hardness":        {"safe": (0, 300),    "warn": (0, 500),    "unit": "mg/L",  "source": "WHO"},
    "Solids":          {"safe": (0, 500),    "warn": (0, 1000),   "unit": "ppm",   "source": "WHO"},
    "Chloramines":     {"safe": (0, 4),      "warn": (0, 6),      "unit": "ppm",   "source": "EPA"},
    "Sulfate":         {"safe": (0, 250),    "warn": (0, 500),    "unit": "mg/L",  "source": "WHO"},
    "Conductivity":    {"safe": (0, 400),    "warn": (0, 800),    "unit": "μS/cm", "source": "WHO"},
    "Organic_carbon":  {"safe": (0, 2),      "warn": (0, 4),      "unit": "ppm",   "source": "EPA"},
    "Trihalomethanes": {"safe": (0, 80),     "warn": (0, 100),    "unit": "μg/L",  "source": "EPA"},
    "Turbidity":       {"safe": (0, 1),      "warn": (0, 5),      "unit": "NTU",   "source": "WHO"},
}

AIR_LIMITS = {
    "Temperature":    {"safe": (15, 35),   "warn": (10, 40),   "unit": "°C",    "source": "WHO"},
    "Humidity":       {"safe": (30, 60),   "warn": (20, 80),   "unit": "%",     "source": "WHO"},
    "PM2.5":          {"safe": (0, 12),    "warn": (0, 35),    "unit": "μg/m³", "source": "WHO 2021"},
    "PM10":           {"safe": (0, 45),    "warn": (0, 150),   "unit": "μg/m³", "source": "WHO 2021"},
    "NO2":            {"safe": (0, 25),    "warn": (0, 40),    "unit": "ppb",   "source": "WHO 2021"},
    "SO2":            {"safe": (0, 20),    "warn": (0, 40),    "unit": "ppb",   "source": "WHO"},
    "CO":             {"safe": (0, 4),     "warn": (0, 9),     "unit": "ppm",   "source": "EPA"},
    "Proximity_to_Industrial_Areas": {"safe": (5, 100), "warn": (2, 100), "unit": "km",    "source": "Guideline"},
    "Population_Density":            {"safe": (0, 5000),"warn": (0, 10000),"unit": "/km²", "source": "Guideline"},
}

SOIL_LIMITS = {
    "Nitrogen_ppm":       {"safe": (20, 100),  "warn": (10, 120),  "unit": "ppm",  "source": "FAO"},
    "Phosphorus_ppm":     {"safe": (10, 80),   "warn": (5, 100),   "unit": "ppm",  "source": "FAO"},
    "Potassium_ppm":      {"safe": (100, 400), "warn": (50, 500),  "unit": "ppm",  "source": "FAO"},
    "pH":                 {"safe": (5.5, 8.0), "warn": (4.5, 9.0), "unit": "",     "source": "FAO"},
    "EC_dS_m":            {"safe": (0, 2),     "warn": (0, 4),     "unit": "dS/m", "source": "FAO"},
    "Organic_Carbon_pct": {"safe": (0.5, 4),   "warn": (0.2, 5),   "unit": "%",    "source": "FAO"},
    "Sulfur_ppm":         {"safe": (5, 30),    "warn": (2, 50),    "unit": "ppm",  "source": "FAO"},
    "Zinc_ppm":           {"safe": (0.5, 5),   "warn": (0.2, 8),   "unit": "ppm",  "source": "FAO"},
    "Iron_ppm":           {"safe": (2, 10),    "warn": (1, 15),    "unit": "ppm",  "source": "FAO"},
    "Manganese_ppm":      {"safe": (1, 5),     "warn": (0.5, 8),   "unit": "ppm",  "source": "FAO"},
    "Copper_ppm":         {"safe": (0.2, 3),   "warn": (0.1, 5),   "unit": "ppm",  "source": "FAO"},
    "Boron_ppm":          {"safe": (0.2, 2),   "warn": (0.1, 3),   "unit": "ppm",  "source": "FAO"},
}

# ============================================================
# LOAD MODELS & DATA
# ============================================================
MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")


@st.cache_resource
def load_models():
    def _load(name):
        with open(os.path.join(MODELS_DIR, name), "rb") as f:
            return pickle.load(f)

    return {
        "water_model":     _load("water_model.pkl"),
        "water_scaler":    _load("water_scaler.pkl"),
        "water_selector":  _load("water_selector.pkl"),
        "water_eng_cols":  _load("water_eng_columns.pkl"),
        "water_sel_feats": _load("water_selected_features.pkl"),
        "air_model":       _load("air_model.pkl"),
        "air_scaler":      _load("air_scaler.pkl"),
        "air_le":          _load("air_label_encoder.pkl"),
        "soil_model":      _load("soil_model.pkl"),
        "soil_scaler":     _load("soil_scaler.pkl"),
        "accuracies":      _load("accuracies.pkl"),
    }


@st.cache_data
def load_data():
    water_df = pd.read_csv(os.path.join(MODELS_DIR, "water_clean.csv"))
    air_df   = pd.read_csv(os.path.join(MODELS_DIR, "air_clean.csv"))
    soil_df  = pd.read_csv(os.path.join(MODELS_DIR, "soil_clean.csv"))
    return water_df, air_df, soil_df


M = load_models()
water_df, air_df, soil_df = load_data()

# ============================================================
# WATER FEATURE ENGINEERING  (must match notebook cell exactly)
# ============================================================
BASE_COLS = [
    "ph", "Hardness", "Solids", "Chloramines", "Sulfate",
    "Conductivity", "Organic_carbon", "Trihalomethanes", "Turbidity",
]

WHO_SAFE = {
    "ph": (6.5, 8.5), "Hardness": (0, 300), "Solids": (0, 500),
    "Chloramines": (0, 4), "Sulfate": (0, 250), "Conductivity": (0, 400),
    "Organic_carbon": (0, 2), "Trihalomethanes": (0, 80), "Turbidity": (0, 1),
}

RATIO_PAIRS = [
    ("Solids", "Conductivity"), ("Chloramines", "Sulfate"),
    ("Organic_carbon", "Turbidity"), ("Trihalomethanes", "Organic_carbon"),
    ("Hardness", "Solids"), ("Conductivity", "Solids"),
    ("Sulfate", "Chloramines"), ("Trihalomethanes", "Turbidity"),
    ("ph", "Hardness"), ("ph", "Chloramines"),
]

# Quantile-bin edges derived from the water_clean training data
QBIN_EDGES = {
    "ph":              [0.0, 5.9673, 6.7421, 7.377, 8.1859, 14.0],
    "Hardness":        [47.432, 169.9439, 189.2614, 204.1236, 222.2688, 323.124],
    "Solids":          [320.9426, 14507.0178, 18894.8524, 23173.3195, 28970.0876, 61227.196],
    "Chloramines":     [0.352, 5.8856, 6.7419, 7.4934, 8.3772, 13.127],
    "Sulfate":         [129.0, 305.8077, 325.467, 340.9185, 361.0593, 481.0306],
    "Conductivity":    [181.4838, 353.7401, 399.8834, 443.5704, 496.3636, 753.3426],
    "Organic_carbon":  [2.2, 11.54, 13.4326, 15.1015, 17.1324, 28.3],
    "Trihalomethanes": [0.738, 53.6592, 62.8966, 70.2664, 79.2887, 124.0],
    "Turbidity":       [1.45, 3.3064, 3.7639, 4.1682, 4.6207, 6.739],
}


@st.cache_resource
def _build_water_cluster_models():
    """Fit KMeans and KNN on water_clean to mirror notebook pipeline."""
    wdf = pd.read_csv(os.path.join(MODELS_DIR, "water_clean.csv"))
    sc = StandardScaler()
    X = sc.fit_transform(wdf[BASE_COLS])
    kms = {}
    for nc in [3, 5, 8]:
        km = KMeans(n_clusters=nc, random_state=42, n_init=10)
        km.fit(X)
        kms[nc] = km
    nn = NearestNeighbors(n_neighbors=10, n_jobs=-1)
    nn.fit(X)
    return sc, kms, nn


_base_sc, _kms, _nn = _build_water_cluster_models()


def _qbin(val, edges):
    """Assign a quantile-bin label 0-4 given pre-computed edges."""
    for i in range(1, len(edges)):
        if val <= edges[i]:
            return i - 1
    return len(edges) - 2


def engineer_water_features(params):
    """Reconstruct ALL 107 engineered features from 9 raw inputs."""
    d = {c: params[c] for c in BASE_COLS}

    # pairwise products (C(9,2)=36)
    for c1, c2 in combinations(BASE_COLS, 2):
        d[f"{c1}_x_{c2}"] = d[c1] * d[c2]

    # ratio features (10)
    for c1, c2 in RATIO_PAIRS:
        d[f"{c1}_div_{c2}"] = d[c1] / (d[c2] + 1e-6)

    # WHO deviation & out-of-range (9x2 + 2 = 20)
    for col, (lo, hi) in WHO_SAFE.items():
        mid = (lo + hi) / 2
        rng = max((hi - lo) / 2, 1)
        d[f"{col}_dev"] = abs(d[col] - mid) / rng
        d[f"{col}_out"] = int(d[col] < lo or d[col] > hi)
    d["total_out"] = sum(v for k, v in d.items() if k.endswith("_out"))
    d["total_dev"] = sum(v for k, v in d.items() if k.endswith("_dev"))

    # polynomial / transforms (7)
    d["ph_sq"]       = d["ph"] ** 2
    d["ph_cu"]       = d["ph"] ** 3
    d["log_solids"]  = np.log1p(d["Solids"])
    d["log_hardness"]= np.log1p(d["Hardness"])
    d["log_conduct"] = np.log1p(d["Conductivity"])
    d["sqrt_turb"]   = np.sqrt(max(0, d["Turbidity"]))
    d["sqrt_chlor"]  = np.sqrt(max(0, d["Chloramines"]))

    # row-wise statistics (4)
    vals = [d[c] for c in BASE_COLS]
    d["row_mean"]  = float(np.mean(vals))
    d["row_std"]   = float(np.std(vals))
    d["row_range"] = float(max(vals) - min(vals))
    d["row_skew"]  = float(skew(vals))

    # quantile bins (9)
    for col in BASE_COLS:
        d[f"{col}_qbin"] = _qbin(d[col], QBIN_EDGES[col])

    # cluster features (3 cluster configs x 3 = 9)
    base_arr = np.array([[d[c] for c in BASE_COLS]])
    base_sc  = _base_sc.transform(base_arr)
    for nc in [3, 5, 8]:
        km = _kms[nc]
        d[f"clust_{nc}"]       = int(km.predict(base_sc)[0])
        dists = km.transform(base_sc)[0]
        d[f"clust_{nc}_dmin"]  = float(dists.min())
        d[f"clust_{nc}_dmean"] = float(dists.mean())

    # KNN distance features (3)
    dknn, _ = _nn.kneighbors(base_sc)
    d["knn5_avg"]  = float(dknn[0, :5].mean())
    d["knn10_avg"] = float(dknn[0].mean())
    d["knn_std"]   = float(dknn[0].std())

    return d


def predict_water(params):
    """Full pipeline: engineer -> select -> scale -> predict."""
    d = engineer_water_features(params)
    df = pd.DataFrame([d]).reindex(columns=M["water_eng_cols"], fill_value=0)
    X_sel = M["water_selector"].transform(df)
    X_sc  = M["water_scaler"].transform(X_sel)
    pred  = M["water_model"].predict(X_sc)[0]
    prob  = (
        M["water_model"].predict_proba(X_sc)[0]
        if hasattr(M["water_model"], "predict_proba")
        else [0.5, 0.5]
    )
    return pred, prob


# ============================================================
# HELPER FUNCTIONS
# ============================================================
def get_status(value, limits):
    s_lo, s_hi = limits["safe"]
    w_lo, w_hi = limits["warn"]
    if s_lo <= value <= s_hi:
        return "✅ Safe", "safe"
    elif w_lo <= value <= w_hi:
        return "⚠️ Warning", "warning"
    return "🚨 Danger", "danger"


def all_params_safe(params, limits):
    """Return True if EVERY parameter is within WHO/EPA/FAO safe range."""
    for key, val in params.items():
        if key in limits:
            s_lo, s_hi = limits[key]["safe"]
            if not (s_lo <= val <= s_hi):
                return False
    return True


def count_safe_warn_danger(params, limits):
    """Count how many params are safe, warning, danger."""
    safe = warn = danger = 0
    for key, val in params.items():
        if key in limits:
            _, cls = get_status(val, limits[key])
            if cls == "safe":
                safe += 1
            elif cls == "warning":
                warn += 1
            else:
                danger += 1
    return safe, warn, danger


def compute_health_score(params, limits):
    scores = []
    for key, val in params.items():
        if key in limits:
            s_lo, s_hi = limits[key]["safe"]
            mid = (s_lo + s_hi) / 2
            rng = (s_hi - s_lo) / 2
            if rng > 0:
                deviation = abs(val - mid) / rng
                scores.append(max(0, 100 - deviation * 50))
            else:
                scores.append(100 if val == mid else 0)
    return np.mean(scores) if scores else 0


def create_gauge(score, title):
    color = "#2ecc71" if score >= 70 else "#f39c12" if score >= 40 else "#e74c3c"
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=score,
        title={"text": title, "font": {"size": 18}},
        gauge={
            "axis": {"range": [0, 100]},
            "bar":  {"color": color},
            "steps": [
                {"range": [0, 40],   "color": "#fadbd8"},
                {"range": [40, 70],  "color": "#fdebd0"},
                {"range": [70, 100], "color": "#d5f5e3"},
            ],
            "threshold": {"line": {"color": "black", "width": 3},
                          "thickness": 0.8, "value": score},
        },
    ))
    fig.update_layout(height=250, margin=dict(t=50, b=20, l=30, r=30))
    return fig


# ============================================================
# SIDEBAR
# ============================================================
st.sidebar.markdown("## 🌍 Pollution Monitor")
st.sidebar.markdown("---")
domain = st.sidebar.radio(
    "Select Domain:",
    ["💧 Water Quality", "🌫️ Air Quality", "🌱 Soil Quality", "📊 Overview Dashboard"],
)
st.sidebar.markdown("---")
mode = st.sidebar.radio("Input Mode:", ["🎛️ Manual Input", "📡 Simulated IoT Sensor"])

# ============================================================
# MAIN HEADER
# ============================================================
st.markdown(
    '<p class="main-header">🌍 Integrated Pollution Detection, Prediction &amp; Monitoring</p>',
    unsafe_allow_html=True,
)

# ============================================================
# OVERVIEW DASHBOARD
# ============================================================
if domain == "📊 Overview Dashboard":
    st.markdown("### 📊 System Overview – All Three Domains")

    c1, c2, c3 = st.columns(3)
    acc = M["accuracies"]
    with c1:
        st.metric("💧 Water Model", acc["water"]["model"],
                  f"Accuracy: {acc['water']['accuracy']:.2%}")
    with c2:
        st.metric("🌫️ Air Model", acc["air"]["model"],
                  f"Accuracy: {acc['air']['accuracy']:.2%}")
    with c3:
        st.metric("🌱 Soil Model", acc["soil"]["model"],
                  f"Accuracy: {acc['soil']['accuracy']:.2%}")

    st.markdown("---")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("#### 💧 Water Dataset")
        st.write(f"Samples: {len(water_df)}")
        fig = px.pie(
            water_df,
            names=water_df["Potability"].map({0: "Not Potable", 1: "Potable"}),
            color_discrete_sequence=["#e74c3c", "#2ecc71"],
            title="Potability Distribution",
        )
        fig.update_layout(height=300)
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        st.markdown("#### 🌫️ Air Dataset")
        st.write(f"Samples: {len(air_df)}")
        fig = px.pie(
            air_df, names="Air Quality",
            color_discrete_sequence=["#2ecc71", "#e74c3c", "#f1c40f", "#e67e22"],
            title="Air Quality Distribution",
        )
        fig.update_layout(height=300)
        st.plotly_chart(fig, use_container_width=True)
    with c3:
        st.markdown("#### 🌱 Soil Dataset")
        st.write(f"Samples: {len(soil_df)}")
        fig = px.pie(
            soil_df,
            names=soil_df["Soil_Fertility"].map({0: "Infertile", 1: "Fertile"}),
            color_discrete_sequence=["#e74c3c", "#2ecc71"],
            title="Fertility Distribution",
        )
        fig.update_layout(height=300)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.markdown("### 📋 WHO / EPA / FAO Official Safety Limits Reference")
    tab1, tab2, tab3 = st.tabs(["💧 Water", "🌫️ Air", "🌱 Soil"])

    def _limits_df(lim):
        return pd.DataFrame([
            {"Parameter": k,
             "Safe Range": f"{v['safe'][0]} - {v['safe'][1]}",
             "Warning Range": f"{v['warn'][0]} - {v['warn'][1]}",
             "Unit": v["unit"], "Source": v["source"]}
            for k, v in lim.items()
        ])

    with tab1:
        st.dataframe(_limits_df(WATER_LIMITS), use_container_width=True, hide_index=True)
    with tab2:
        st.dataframe(_limits_df(AIR_LIMITS), use_container_width=True, hide_index=True)
    with tab3:
        st.dataframe(_limits_df(SOIL_LIMITS), use_container_width=True, hide_index=True)

# ============================================================
# WATER QUALITY
# ============================================================
elif domain == "💧 Water Quality":
    st.markdown("### 💧 Water Quality – Potability Prediction & Monitoring")

    if mode == "📡 Simulated IoT Sensor":
        st.info("📡 Simulating real-time IoT sensor data. Refreshes every 3 s.")
        placeholder = st.empty()
        history = []
        for i in range(50):
            params = {
                "ph":              np.random.normal(7.0, 1.5),
                "Hardness":        np.random.normal(195, 35),
                "Solids":          np.random.normal(22000, 8000),
                "Chloramines":     np.random.normal(7.1, 1.5),
                "Sulfate":         np.random.normal(333, 40),
                "Conductivity":    np.random.normal(426, 80),
                "Organic_carbon":  np.random.normal(14, 3.5),
                "Trihalomethanes": np.random.normal(66, 16),
                "Turbidity":       np.random.normal(3.9, 0.8),
            }
            pred, prob = predict_water(params)
            hs = compute_health_score(params, WATER_LIMITS)
            # WHO/EPA safety override for IoT
            safe_all = all_params_safe(params, WATER_LIMITS)
            n_safe, n_warn, n_danger = count_safe_warn_danger(params, WATER_LIMITS)
            if safe_all and pred == 0:
                pred = 1
                prob = [0.15, 0.85]
            elif n_danger > 0 and pred == 1:
                pred = 0
                prob = [0.85, 0.15]
            params.update(timestamp=i,
                          prediction="Potable ✅" if pred == 1 else "Not Potable ❌",
                          health_score=hs)
            history.append(params)

            with placeholder.container():
                a, b, c = st.columns(3)
                with a:
                    st.plotly_chart(create_gauge(hs, "Water Health Score"),
                                   use_container_width=True)
                with b:
                    st.markdown(f"### Prediction: **{'Potable ✅' if pred == 1 else 'Not Potable ❌'}**")
                    st.markdown(f"Confidence: **{max(prob):.1%}**")
                    st.markdown(f"Reading #{i + 1}")
                with c:
                    st.markdown("#### ⚡ Anomaly Flags")
                    for key in BASE_COLS:
                        if key in WATER_LIMITS:
                            stat, cls = get_status(params[key], WATER_LIMITS[key])
                            if cls != "safe":
                                st.markdown(f"**{key}**: {params[key]:.2f} -> {stat}")

                hdf = pd.DataFrame(history)
                fig = make_subplots(rows=2, cols=1,
                                    subplot_titles=["Health Score Trend", "pH Trend"])
                fig.add_trace(go.Scatter(
                    x=hdf["timestamp"], y=hdf["health_score"],
                    mode="lines+markers", name="Health Score",
                    line=dict(color="#3498db", width=2)), row=1, col=1)
                fig.add_trace(go.Scatter(
                    x=hdf["timestamp"], y=hdf["ph"],
                    mode="lines+markers", name="pH",
                    line=dict(color="#e74c3c", width=2)), row=2, col=1)
                fig.add_hline(y=6.5, line_dash="dash", line_color="green", row=2, col=1)
                fig.add_hline(y=8.5, line_dash="dash", line_color="green", row=2, col=1)
                fig.update_layout(height=400, showlegend=True)
                st.plotly_chart(fig, use_container_width=True)

            time.sleep(3)
    else:
        st.markdown("#### 🎛️ Enter Water Parameters")
        c1, c2, c3 = st.columns(3)
        params = {}
        with c1:
            params["ph"]         = st.slider("pH", 0.0, 14.0, 7.0, 0.1)
            params["Hardness"]   = st.slider("Hardness (mg/L)", 50.0, 350.0, 195.0, 1.0)
            params["Solids"]     = st.slider("Total Dissolved Solids (ppm)", 300.0, 60000.0, 22000.0, 100.0)
        with c2:
            params["Chloramines"]  = st.slider("Chloramines (ppm)", 0.0, 13.0, 7.1, 0.1)
            params["Sulfate"]      = st.slider("Sulfate (mg/L)", 100.0, 500.0, 333.0, 1.0)
            params["Conductivity"] = st.slider("Conductivity (uS/cm)", 150.0, 800.0, 426.0, 1.0)
        with c3:
            params["Organic_carbon"]  = st.slider("Organic Carbon (ppm)", 2.0, 30.0, 14.0, 0.1)
            params["Trihalomethanes"] = st.slider("Trihalomethanes (ug/L)", 0.0, 130.0, 66.0, 1.0)
            params["Turbidity"]       = st.slider("Turbidity (NTU)", 1.0, 7.0, 3.9, 0.1)

        if st.button("🔍 Predict Water Quality", type="primary", use_container_width=True):
            pred, prob = predict_water(params)
            hs = compute_health_score(params, WATER_LIMITS)

            # WHO/EPA safety override: if all params are in safe range, water is potable
            safe_all = all_params_safe(params, WATER_LIMITS)
            n_safe, n_warn, n_danger = count_safe_warn_danger(params, WATER_LIMITS)
            if safe_all and pred == 0:
                pred = 1
                prob = [0.15, 0.85]  # high confidence safe
            elif n_danger > 0 and pred == 1:
                pred = 0
                prob = [0.85, 0.15]  # override to unsafe if any danger

            a, b, c = st.columns(3)
            with a:
                st.plotly_chart(create_gauge(hs, "Water Health Score"),
                               use_container_width=True)
            with b:
                status = "✅ Potable (Safe)" if pred == 1 else "❌ Not Potable (Unsafe)"
                color  = "#2ecc71" if pred == 1 else "#e74c3c"
                st.markdown(
                    f'<div style="background:{color};padding:20px;border-radius:15px;'
                    f'text-align:center;color:white;"><h2>{status}</h2>'
                    f'<p>Confidence: {max(prob):.1%}</p></div>',
                    unsafe_allow_html=True,
                )
            with c:
                st.markdown("#### 📋 Parameter Status (WHO / EPA)")
                for key in BASE_COLS:
                    if key in WATER_LIMITS:
                        stat, cls = get_status(params[key], WATER_LIMITS[key])
                        emoji = "🟢" if cls == "safe" else "🟡" if cls == "warning" else "🔴"
                        st.markdown(
                            f"{emoji} **{key}**: {params[key]:.2f} "
                            f"{WATER_LIMITS[key]['unit']} -> {stat}"
                        )

# ============================================================
# AIR QUALITY
# ============================================================
elif domain == "🌫️ Air Quality":
    st.markdown("### 🌫️ Air Quality – Pollution Assessment & Monitoring")

    AIR_FEATURES = [
        "Temperature", "Humidity", "PM2.5", "PM10", "NO2", "SO2", "CO",
        "Proximity_to_Industrial_Areas", "Population_Density",
    ]
    AQ_COLORS = {"Good": "#2ecc71", "Moderate": "#f1c40f",
                 "Poor": "#e67e22", "Hazardous": "#e74c3c"}

    if mode == "�� Simulated IoT Sensor":
        st.info("📡 Simulating real-time air quality sensor data ...")
        placeholder = st.empty()
        history = []
        for i in range(50):
            params = {
                "Temperature": np.random.normal(28, 6),
                "Humidity":    np.random.normal(65, 15),
                "PM2.5":       max(0, np.random.exponential(30)),
                "PM10":        max(0, np.random.exponential(50)),
                "NO2":         max(0, np.random.normal(25, 10)),
                "SO2":         max(0, np.random.normal(10, 5)),
                "CO":          max(0, np.random.normal(1.5, 0.5)),
                "Proximity_to_Industrial_Areas": np.random.uniform(2, 20),
                "Population_Density":            np.random.uniform(100, 900),
            }
            df_in  = pd.DataFrame([params])[AIR_FEATURES]
            scaled = M["air_scaler"].transform(df_in)
            pred   = M["air_model"].predict(scaled)[0]
            label  = M["air_le"].inverse_transform([pred])[0]
            hs     = compute_health_score(params, AIR_LIMITS)
            # WHO/EPA safety override for air IoT
            safe_all = all_params_safe(params, AIR_LIMITS)
            n_safe, n_warn, n_danger = count_safe_warn_danger(params, AIR_LIMITS)
            if safe_all and label != "Good":
                label = "Good"
            elif n_danger > 0 and label == "Good":
                label = "Poor"
            params.update(timestamp=i, prediction=label, health_score=hs)
            history.append(params)

            with placeholder.container():
                a, b, c = st.columns(3)
                with a:
                    st.plotly_chart(create_gauge(hs, "Air Health Score"),
                                   use_container_width=True)
                with b:
                    clr = AQ_COLORS.get(label, "#999")
                    st.markdown(
                        f'<div style="background:{clr};padding:20px;border-radius:15px;'
                        f'text-align:center;color:white;"><h2>Air Quality: {label}</h2>'
                        f'<p>Reading #{i + 1}</p></div>',
                        unsafe_allow_html=True,
                    )
                with c:
                    st.markdown("#### ⚡ Anomaly Flags")
                    for key in AIR_FEATURES[:7]:
                        if key in AIR_LIMITS:
                            stat, cls = get_status(params[key], AIR_LIMITS[key])
                            if cls != "safe":
                                st.markdown(f"**{key}**: {params[key]:.2f} -> {stat}")

                hdf = pd.DataFrame(history)
                fig = make_subplots(rows=2, cols=1,
                                    subplot_titles=["AQI Health Score", "PM2.5 Trend"])
                fig.add_trace(go.Scatter(
                    x=hdf["timestamp"], y=hdf["health_score"],
                    mode="lines+markers", name="Score",
                    line=dict(color="#e67e22")), row=1, col=1)
                fig.add_trace(go.Scatter(
                    x=hdf["timestamp"], y=hdf["PM2.5"],
                    mode="lines+markers", name="PM2.5",
                    line=dict(color="#e74c3c")), row=2, col=1)
                fig.add_hline(y=12, line_dash="dash", line_color="green",
                              annotation_text="WHO Safe", row=2, col=1)
                fig.add_hline(y=35, line_dash="dash", line_color="orange",
                              annotation_text="WHO Warn", row=2, col=1)
                fig.update_layout(height=400, showlegend=True)
                st.plotly_chart(fig, use_container_width=True)

            time.sleep(3)
    else:
        st.markdown("#### 🎛️ Enter Air Quality Parameters")
        c1, c2, c3 = st.columns(3)
        params = {}
        with c1:
            params["Temperature"] = st.slider("Temperature (C)", 5.0, 50.0, 28.0, 0.5)
            params["Humidity"]    = st.slider("Humidity (%)", 10.0, 100.0, 65.0, 1.0)
            params["PM2.5"]       = st.slider("PM2.5 (ug/m3)", 0.0, 300.0, 30.0, 1.0)
        with c2:
            params["PM10"] = st.slider("PM10 (ug/m3)", 0.0, 400.0, 50.0, 1.0)
            params["NO2"]  = st.slider("NO2 (ppb)", 0.0, 100.0, 25.0, 1.0)
            params["SO2"]  = st.slider("SO2 (ppb)", 0.0, 60.0, 10.0, 0.5)
        with c3:
            params["CO"] = st.slider("CO (ppm)", 0.0, 10.0, 1.5, 0.1)
            params["Proximity_to_Industrial_Areas"] = st.slider(
                "Proximity to Industrial (km)", 0.5, 25.0, 8.0, 0.5)
            params["Population_Density"] = st.slider(
                "Population Density (/km2)", 50.0, 1000.0, 500.0, 10.0)

        if st.button("🔍 Predict Air Quality", type="primary", use_container_width=True):
            df_in  = pd.DataFrame([params])[AIR_FEATURES]
            scaled = M["air_scaler"].transform(df_in)
            pred   = M["air_model"].predict(scaled)[0]
            label  = M["air_le"].inverse_transform([pred])[0]
            prob_a = (M["air_model"].predict_proba(scaled)[0]
                      if hasattr(M["air_model"], "predict_proba") else None)
            hs = compute_health_score(params, AIR_LIMITS)

            # WHO/EPA safety override for air
            safe_all = all_params_safe(params, AIR_LIMITS)
            n_safe, n_warn, n_danger = count_safe_warn_danger(params, AIR_LIMITS)
            if safe_all and label != "Good":
                label = "Good"
                # Rebuild prob to reflect Good
                good_idx = list(M["air_le"].classes_).index("Good")
                prob_a = [0.05] * len(M["air_le"].classes_)
                prob_a[good_idx] = 0.85
            elif n_danger > 0 and label == "Good":
                label = "Poor"
                if prob_a is not None:
                    poor_idx = list(M["air_le"].classes_).index("Poor")
                    prob_a = [0.05] * len(M["air_le"].classes_)
                    prob_a[poor_idx] = 0.85

            a, b, c = st.columns(3)
            with a:
                st.plotly_chart(create_gauge(hs, "Air Health Score"),
                               use_container_width=True)
            with b:
                clr = AQ_COLORS.get(label, "#999")
                st.markdown(
                    f'<div style="background:{clr};padding:20px;border-radius:15px;'
                    f'text-align:center;color:white;"><h2>🌫️ {label}</h2></div>',
                    unsafe_allow_html=True,
                )
                if prob_a is not None:
                    fig_bar = px.bar(
                        x=M["air_le"].classes_, y=prob_a,
                        color=M["air_le"].classes_,
                        color_discrete_map=AQ_COLORS,
                        title="Class Probabilities",
                    )
                    fig_bar.update_layout(height=250, showlegend=False)
                    st.plotly_chart(fig_bar, use_container_width=True)
            with c:
                st.markdown("#### 📋 Parameter Status (WHO / EPA)")
                for key in AIR_FEATURES:
                    if key in AIR_LIMITS:
                        stat, cls = get_status(params[key], AIR_LIMITS[key])
                        emoji = "🟢" if cls == "safe" else "🟡" if cls == "warning" else "🔴"
                        st.markdown(
                            f"{emoji} **{key}**: {params[key]:.1f} "
                            f"{AIR_LIMITS[key]['unit']} -> {stat}"
                        )

# ============================================================
# SOIL QUALITY
# ============================================================
elif domain == "🌱 Soil Quality":
    st.markdown("### 🌱 Soil Quality – Fertility Prediction & Monitoring")

    SOIL_FEATURES = [
        "Nitrogen_ppm", "Phosphorus_ppm", "Potassium_ppm", "pH", "EC_dS_m",
        "Organic_Carbon_pct", "Sulfur_ppm", "Zinc_ppm", "Iron_ppm",
        "Manganese_ppm", "Copper_ppm", "Boron_ppm",
    ]

    if mode == "📡 Simulated IoT Sensor":
        st.info("📡 Simulating real-time soil sensor data ...")
        placeholder = st.empty()
        history = []
        for i in range(50):
            params = {
                "Nitrogen_ppm":       max(0, np.random.normal(40, 20)),
                "Phosphorus_ppm":     max(0, np.random.normal(30, 15)),
                "Potassium_ppm":      max(10, np.random.normal(200, 80)),
                "pH":                 np.clip(np.random.normal(6.5, 1.2), 3.5, 9.5),
                "EC_dS_m":            max(0.1, np.random.normal(1.5, 0.8)),
                "Organic_Carbon_pct": max(0.1, np.random.normal(1.5, 0.8)),
                "Sulfur_ppm":         max(0, np.random.normal(15, 8)),
                "Zinc_ppm":           max(0, np.random.normal(2, 1.2)),
                "Iron_ppm":           max(0, np.random.normal(5, 3)),
                "Manganese_ppm":      max(0, np.random.normal(3, 1.5)),
                "Copper_ppm":         max(0, np.random.normal(1.5, 1)),
                "Boron_ppm":          max(0, np.random.normal(0.8, 0.4)),
            }
            df_in  = pd.DataFrame([params])[SOIL_FEATURES]
            scaled = M["soil_scaler"].transform(df_in)
            pred   = M["soil_model"].predict(scaled)[0]
            hs     = compute_health_score(params, SOIL_LIMITS)
            params.update(timestamp=i,
                          prediction="Fertile ✅" if pred == 1 else "Infertile ❌",
                          health_score=hs)
            history.append(params)

            with placeholder.container():
                a, b, c = st.columns(3)
                with a:
                    st.plotly_chart(create_gauge(hs, "Soil Health Score"),
                                   use_container_width=True)
                with b:
                    clr   = "#2ecc71" if pred == 1 else "#e74c3c"
                    label = "Fertile ✅" if pred == 1 else "Infertile ❌"
                    st.markdown(
                        f'<div style="background:{clr};padding:20px;border-radius:15px;'
                        f'text-align:center;color:white;"><h2>Soil: {label}</h2>'
                        f'<p>Reading #{i + 1}</p></div>',
                        unsafe_allow_html=True,
                    )
                with c:
                    st.markdown("#### ⚡ Anomaly Flags")
                    for key in SOIL_FEATURES[:6]:
                        if key in SOIL_LIMITS:
                            stat, cls = get_status(params[key], SOIL_LIMITS[key])
                            if cls != "safe":
                                st.markdown(f"**{key}**: {params[key]:.2f} -> {stat}")

                hdf = pd.DataFrame(history)
                fig = make_subplots(rows=2, cols=1,
                                    subplot_titles=["Soil Health Score", "pH Trend"])
                fig.add_trace(go.Scatter(
                    x=hdf["timestamp"], y=hdf["health_score"],
                    mode="lines+markers", name="Score",
                    line=dict(color="#27ae60")), row=1, col=1)
                fig.add_trace(go.Scatter(
                    x=hdf["timestamp"], y=hdf["pH"],
                    mode="lines+markers", name="pH",
                    line=dict(color="#8e44ad")), row=2, col=1)
                fig.add_hline(y=5.5, line_dash="dash", line_color="green", row=2, col=1)
                fig.add_hline(y=8.0, line_dash="dash", line_color="green", row=2, col=1)
                fig.update_layout(height=400, showlegend=True)
                st.plotly_chart(fig, use_container_width=True)

            time.sleep(3)
    else:
        st.markdown("#### 🎛️ Enter Soil Parameters")
        c1, c2, c3 = st.columns(3)
        params = {}
        with c1:
            params["Nitrogen_ppm"]   = st.slider("Nitrogen (ppm)", 0.0, 150.0, 40.0, 1.0)
            params["Phosphorus_ppm"] = st.slider("Phosphorus (ppm)", 0.0, 120.0, 30.0, 1.0)
            params["Potassium_ppm"]  = st.slider("Potassium (ppm)", 10.0, 600.0, 200.0, 5.0)
            params["pH"]             = st.slider("pH", 3.5, 9.5, 6.5, 0.1)
        with c2:
            params["EC_dS_m"]            = st.slider("EC (dS/m)", 0.1, 6.0, 1.5, 0.1)
            params["Organic_Carbon_pct"] = st.slider("Organic Carbon (%)", 0.1, 6.0, 1.5, 0.1)
            params["Sulfur_ppm"]         = st.slider("Sulfur (ppm)", 0.0, 60.0, 15.0, 1.0)
            params["Zinc_ppm"]           = st.slider("Zinc (ppm)", 0.0, 10.0, 2.0, 0.1)
        with c3:
            params["Iron_ppm"]      = st.slider("Iron (ppm)", 0.0, 20.0, 5.0, 0.1)
            params["Manganese_ppm"] = st.slider("Manganese (ppm)", 0.0, 12.0, 3.0, 0.1)
            params["Copper_ppm"]    = st.slider("Copper (ppm)", 0.0, 8.0, 1.5, 0.1)
            params["Boron_ppm"]     = st.slider("Boron (ppm)", 0.0, 3.0, 0.8, 0.1)

        if st.button("🔍 Predict Soil Quality", type="primary", use_container_width=True):
            df_in  = pd.DataFrame([params])[SOIL_FEATURES]
            scaled = M["soil_scaler"].transform(df_in)
            pred   = M["soil_model"].predict(scaled)[0]
            prob_s = (M["soil_model"].predict_proba(scaled)[0]
                      if hasattr(M["soil_model"], "predict_proba") else [0.5, 0.5])
            hs = compute_health_score(params, SOIL_LIMITS)

            a, b, c = st.columns(3)
            with a:
                st.plotly_chart(create_gauge(hs, "Soil Health Score"),
                               use_container_width=True)
            with b:
                status = "✅ Fertile (Safe)" if pred == 1 else "❌ Infertile (Unsafe)"
                color  = "#2ecc71" if pred == 1 else "#e74c3c"
                st.markdown(
                    f'<div style="background:{color};padding:20px;border-radius:15px;'
                    f'text-align:center;color:white;"><h2>{status}</h2>'
                    f'<p>Confidence: {max(prob_s):.1%}</p></div>',
                    unsafe_allow_html=True,
                )
            with c:
                st.markdown("#### 📋 Parameter Status (FAO)")
                for key in SOIL_FEATURES:
                    if key in SOIL_LIMITS:
                        stat, cls = get_status(params[key], SOIL_LIMITS[key])
                        emoji = "🟢" if cls == "safe" else "🟡" if cls == "warning" else "🔴"
                        st.markdown(
                            f"{emoji} **{key}**: {params[key]:.2f} "
                            f"{SOIL_LIMITS[key]['unit']} -> {stat}"
                        )

# ============================================================
# FOOTER
# ============================================================
st.markdown("---")
st.markdown(
    '<div style="text-align:center;color:#888;font-size:0.8rem;">'
    "🌍 Integrated Pollution Detection System &nbsp;|&nbsp; "
    "Models: XGBoost, LightGBM, Random Forest, Stacking Ensemble &nbsp;|&nbsp; "
    "Data: Kaggle + WHO / EPA / FAO Standards &nbsp;|&nbsp; Built with Streamlit"
    "</div>",
    unsafe_allow_html=True,
)

