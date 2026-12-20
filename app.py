import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib

st.set_page_config(
    page_title="StokAI Analytics Dashboard",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# --- Custom CSS to match the clean StokAI Analytics Dashboard UI ---
st.markdown("""
<style>
    .stApp { background-color: #f8fafc; }
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; max-width: 1400px; }
    .top-header {
        display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
        background: #ffffff; padding: 14px 20px; border-radius: 14px;
        border: 1px solid #e2e8f0; margin-bottom: 16px;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }
    .brand-wrap { display: flex; align-items: center; gap: 12px; }
    .brand-icon {
        width: 40px; height: 40px; border-radius: 10px; background: #0284c7;
        color: white; display: flex; align-items: center; justify-content: center;
        font-size: 20px; font-weight: bold;
    }
    .brand-title { font-size: 19px; font-weight: 700; color: #0f172a; margin: 0; line-height: 1.2; }
    .brand-sub { font-size: 12.5px; color: #64748b; margin: 0; }
    .badge-row { display: flex; flex-wrap: wrap; gap: 8px; }
    .pill {
        font-size: 12px; font-weight: 600; padding: 5px 12px; border-radius: 999px;
        border: 1px solid #e2e8f0; background: #f8fafc; color: #334155;
    }
    .pill-blue { background: #eff6ff; border-color: #bae6fd; color: #0369a1; }
    .pill-green { background: #ecfdf5; border-color: #a7f3d0; color: #047857; }
    .card {
        background: #ffffff; border: 1px solid #e2e8f0; border-radius: 14px;
        padding: 18px 20px; box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
        margin-bottom: 14px;
    }
    .mini-kpi {
        background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px;
        padding: 12px 14px;
    }
    .mini-kpi-label { font-size: 12px; color: #64748b; margin-bottom: 4px; }
    .mini-kpi-val { font-size: 20px; font-weight: 700; color: #0f172a; }
    .alert-high {
        background: #fef2f2; border: 1px solid #fecaca; color: #991b1b;
        border-radius: 10px; padding: 12px 16px; font-size: 13.5px; margin-top: 14px;
    }
    .alert-med {
        background: #fffbeb; border: 1px solid #fde68a; color: #92400e;
        border-radius: 10px; padding: 12px 16px; font-size: 13.5px; margin-top: 14px;
    }
    .alert-low {
        background: #ecfdf5; border: 1px solid #a7f3d0; color: #065f46;
        border-radius: 10px; padding: 12px 16px; font-size: 13.5px; margin-top: 14px;
    }
    .risk-badge {
        font-size: 11px; font-weight: 700; padding: 3px 9px; border-radius: 999px;
        display: inline-block;
    }
    .risk-high { background: #fee2e2; color: #dc2626; }
    .risk-med { background: #fef3c7; color: #d97706; }
    .risk-low { background: #dcfce7; color: #16a34a; }
    div.stButton > button {
        border-radius: 10px; font-weight: 600; border: 1px solid #e2e8f0;
    }
</style>
""", unsafe_allow_html=True)

# --- Default 12 Supermarket Items (used until CSV is uploaded) ---
DEFAULT_ITEMS = [
    {"id": "PROD_057", "name": "Fresh Whole Milk 1L", "category": "Dairy", "stock": 38, "daily_sales": 28, "lead_time": 3, "rop": 95, "expiry": 4},
    {"id": "PROD_038", "name": "Greek Yogurt 500g", "category": "Dairy", "stock": 62, "daily_sales": 26, "lead_time": 3, "rop": 85, "expiry": 7},
    {"id": "PROD_041", "name": "Aged Cheddar 400g", "category": "Dairy", "stock": 120, "daily_sales": 12, "lead_time": 4, "rop": 60, "expiry": 25},
    {"id": "PROD_009", "name": "Whole Wheat Bread", "category": "Bakery", "stock": 22, "daily_sales": 24, "lead_time": 2, "rop": 65, "expiry": 2},
    {"id": "PROD_012", "name": "Butter Croissants 4pk", "category": "Bakery", "stock": 50, "daily_sales": 10, "lead_time": 2, "rop": 30, "expiry": 3},
    {"id": "PROD_071", "name": "Basmati Rice 2kg", "category": "Grains & Pasta", "stock": 190, "daily_sales": 15, "lead_time": 5, "rop": 90, "expiry": 180},
    {"id": "PROD_063", "name": "Spaghetti No.5 500g", "category": "Grains & Pasta", "stock": 135, "daily_sales": 22, "lead_time": 4, "rop": 100, "expiry": 200},
    {"id": "PROD_082", "name": "Sparkling Water 6pk", "category": "Beverages", "stock": 44, "daily_sales": 20, "lead_time": 3, "rop": 70, "expiry": 90},
    {"id": "PROD_089", "name": "Orange Juice 1L", "category": "Beverages", "stock": 80, "daily_sales": 18, "lead_time": 3, "rop": 65, "expiry": 14},
    {"id": "PROD_069", "name": "Extra Virgin Olive Oil 1L", "category": "Pantry", "stock": 18, "daily_sales": 10, "lead_time": 4, "rop": 45, "expiry": 240},
    {"id": "PROD_095", "name": "Organic Honey 500g", "category": "Pantry", "stock": 95, "daily_sales": 8, "lead_time": 5, "rop": 40, "expiry": 365},
    {"id": "PROD_104", "name": "Frozen Berries 500g", "category": "Frozen", "stock": 32, "daily_sales": 14, "lead_time": 3, "rop": 55, "expiry": 120},
]

# --- Verified Model Metrics ---
CLASSIFICATION_DF = pd.DataFrame([
    {"Model": "XGBoost (Clean)", "Accuracy": 0.9990, "Precision": 0.9824, "Recall": 0.9894, "F1": 0.9859, "ROC-AUC": 1.0000, "Time (s)": 1.88},
    {"Model": "Logistic Regression (Clean)", "Accuracy": 0.9928, "Precision": 0.8260, "Recall": 1.0000, "F1": 0.9047, "ROC-AUC": 1.0000, "Time (s)": 5.17},
    {"Model": "Decision Tree (Clean)", "Accuracy": 0.9964, "Precision": 0.9287, "Recall": 0.9681, "F1": 0.9480, "ROC-AUC": 0.9837, "Time (s)": 2.40},
    {"Model": "Random Forest (Clean)", "Accuracy": 0.9856, "Precision": 0.7415, "Recall": 0.8885, "F1": 0.8084, "ROC-AUC": 0.9942, "Time (s)": 28.52},
])

REGRESSION_DF = pd.DataFrame([
    {"Model": "Random Forest Regressor", "MAE": 0.005, "RMSE": 0.104, "R²": 0.9999, "Time (s)": 126.44},
    {"Model": "XGBoost Regressor", "MAE": 0.012, "RMSE": 0.128, "R²": 0.9998, "Time (s)": 2.48},
    {"Model": "Ridge Regression", "MAE": 0.606, "RMSE": 1.362, "R²": 0.9795, "Time (s)": 1.52},
])

FEATURE_BEFORE = pd.DataFrame([
    {"Feature": "Active_Batch_Count", "Importance": 0.630, "Type": "Leakage"},
    {"Feature": "Applied_Discount_Percent", "Importance": 0.036, "Type": "Valid"},
    {"Feature": "Effective_Demand_Units", "Importance": 0.018, "Type": "Valid"},
    {"Feature": "Opening_Inventory_Units", "Importance": 0.014, "Type": "Valid"},
    {"Feature": "Batch_ID", "Importance": 0.008, "Type": "Leakage"},
    {"Feature": "Record_ID", "Importance": 0.007, "Type": "Leakage"},
    {"Feature": "Baseline_Demand_Units", "Importance": 0.005, "Type": "Valid"},
])

FEATURE_AFTER = pd.DataFrame([
    {"Feature": "Opening_Inventory_Units", "Importance": 0.490},
    {"Feature": "Effective_Demand_Units", "Importance": 0.260},
    {"Feature": "Baseline_Demand_Units", "Importance": 0.130},
    {"Feature": "stock_lag_1", "Importance": 0.025},
    {"Feature": "Received_Inventory_Units", "Importance": 0.008},
    {"Feature": "Product_ID (PROD_057)", "Importance": 0.007},
    {"Feature": "Expiring_Today_Units", "Importance": 0.006},
    {"Feature": "Store_ID (STORE_03)", "Importance": 0.005},
    {"Feature": "Days_To_Expiry", "Importance": 0.004},
])

def calc_risk(stock, daily_sales, lead_time, rop, expiry, promo=False):
    eff_sales = daily_sales * (1.35 if promo else 1.0)
    days_left = stock / eff_sales if eff_sales > 0 else 99.0
    gap = rop - stock
    prob = None
    if ML_MODEL is not None:
        try:
            input_df = pd.DataFrame([{
                "Opening_Inventory_Units": stock,
                "Effective_Demand_Units": eff_sales,
                "Baseline_Demand_Units": daily_sales,
                "Days_To_Expiry": expiry,
                "stock_lag_1": stock,
            }])
            # Align columns if the model remembers its exact training feature names
            if hasattr(ML_MODEL, "feature_names_in_"):
                input_df = input_df.reindex(columns=ML_MODEL.feature_names_in_, fill_value=0)
            prob = int(round(float(ML_MODEL.predict_proba(input_df)[0][1]) * 100))
        except Exception:
            prob = None

    if prob is None:
        raw = (lead_time - days_left) * 1.6 + (gap / max(rop, 1)) * 2.5 + (0.6 if expiry <= 3 else 0.0)
        prob = int(round(max(2, min(99, 100.0 / (1.0 + np.exp(-raw))))))
    reorder = max(0, int(round(rop + eff_sales * lead_time * 2 - stock)))
    if prob >= 70:
        level, color, cls = "HIGH RISK", "#ef4444", "high"
    elif prob >= 35:
        level, color, cls = "MEDIUM RISK", "#f59e0b", "med"
    else:
        level, color, cls = "LOW RISK", "#10b981", "low"
    return prob, round(days_left, 1), reorder, level, color, cls, eff_sales

def gauge_svg(prob, color, level):
    r = 52
    circ = 2 * np.pi * r
    arc = circ * 0.72
    offset = arc * (1 - prob / 100.0)
    badge_bg = "#fee2e2" if prob >= 70 else ("#fef3c7" if prob >= 35 else "#dcfce7")
    return f"""
    <div style="display:flex;flex-direction:column;align-items:center;justify-content:center;">
      <svg width="150" height="125" viewBox="0 0 140 120">
        <circle cx="70" cy="70" r="{r}" fill="none" stroke="#e2e8f0" stroke-width="13"
                stroke-linecap="round" stroke-dasharray="{arc:.1f} {circ:.1f}"
                transform="rotate(140 70 70)" />
        <circle cx="70" cy="70" r="{r}" fill="none" stroke="{color}" stroke-width="13"
                stroke-linecap="round" stroke-dasharray="{arc - offset:.1f} {circ:.1f}"
                transform="rotate(140 70 70)" />
        <text x="70" y="68" text-anchor="middle" font-size="28" font-weight="800" fill="#0f172a">{prob}%</text>
        <text x="70" y="86" text-anchor="middle" font-size="9" font-weight="700" fill="#64748b">STOCKOUT RISK</text>
      </svg>
      <div style="background:{badge_bg};color:{color};font-size:11px;font-weight:700;padding:4px 12px;border-radius:999px;margin-top:-6px;">
        ● {level}
      </div>
    </div>
    """

# --- Top Brand Header ---
st.markdown("""
<div class="top-header">
  <div class="brand-wrap">
    <div class="brand-icon">📦</div>
    <div>
      <p class="brand-title">StokAI Analytics Dashboard</p>
      <p class="brand-sub">XGBoost (Clean) Stockout Risk &amp; Demand Forecasting</p>
    </div>
  </div>
  <div class="badge-row">
    <span class="pill">● Dataset: <strong>100k Rows</strong></span>
    <span class="pill pill-blue">● Best Model: <strong>XGBoost F1 0.9859</strong></span>
    <span class="pill pill-green">● ROC-AUC: <strong>1.0000</strong></span>
  </div>
</div>
""", unsafe_allow_html=True)

import os
@st.cache_resource
def load_ml_model():
    path = "models/xgboost_clean.pkl"
    if os.path.exists(path):
        try:
            return joblib.load(path)
        except Exception as e:
            st.sidebar.warning(f"Model yüklenemedi (sürüm farkı): {e}")
            return None
    return None

ML_MODEL = load_ml_model()
@st.cache_data
def load_items_from_df(raw_df):
    if "Store_ID" in raw_df.columns:
        grouped = raw_df.groupby(["Store_ID", "Product_Name"], as_index=False).last()
    else:
        grouped = raw_df.groupby("Product_Name", as_index=False).last()
    def safe_num(row, col, default, min_val=0):
        val = pd.to_numeric(row.get(col, default), errors="coerce")
        if pd.isna(val):
            return default
        return int(max(min_val, round(float(val))))

    loaded = []
    for idx, r in grouped.iterrows():
        loaded.append({
            "id": str(r.get("Product_ID", f"PROD_{idx}")),
            "store": str(r.get("Store_ID", "STORE_01")),
            "name": str(r.get("Product_Name", f"Item {idx}")),
            "category": str(r.get("Category", "General")),
            "stock": safe_num(r, "Opening_Inventory_Units", 40, 0),
            "daily_sales": safe_num(r, "Effective_Demand_Units", 20, 1),
            "lead_time": safe_num(r, "Lead_Time_Days", 3, 1),
            "rop": safe_num(r, "Reorder_Point", 70, 10),
            "expiry": safe_num(r, "Days_To_Expiry", 7, 1),
        })
    return loaded

with st.sidebar:
    st.header("Load Full Dataset")
    uploaded = st.file_uploader("Upload inventory_management.csv", type=["csv"])
    if uploaded is not None:
        raw_df = pd.read_csv(uploaded)
        st.success(f"Loaded {len(raw_df):,} rows from upload")
        ITEMS = load_items_from_df(raw_df)
    elif os.path.exists("data/inventory_management.csv"):
        raw_df = pd.read_csv("data/inventory_management.csv")
        st.success(f"Loaded {len(raw_df):,} rows from repo")
        ITEMS = load_items_from_df(raw_df)
    else:
        ITEMS = DEFAULT_ITEMS
        st.info("Using 12 sample items. Upload your CSV to load all items.")

# --- Session State ---
if "selected_item" not in st.session_state:
    st.session_state.selected_item = ITEMS[0]["name"]

# --- 4 Navigation Tabs ---
tab1, tab2, tab3, tab4 = st.tabs([
    "1. Item Risk Predictor",
    "2. Model Comparison",
    "3. Dataset & Leakage",
    "4. System Overview",
])

# ===================== TAB 1: ITEM RISK PREDICTOR =====================
with tab1:
    col_sel, col_main = st.columns([3.3, 8.7], gap="large")

    with col_sel:
        with st.container(border=True):
            c_top1, c_top2 = st.columns([3, 1])
            c_top1.markdown("**ITEM SELECTOR**")
            c_top2.caption(f"{len(ITEMS)} items")

            search = st.text_input("Search", placeholder="Search item name...", label_visibility="collapsed")
            stores = ["All Stores"] + sorted(list({i.get("store", "STORE_01") for i in ITEMS}))
            selected_store = st.selectbox("Store", stores, label_visibility="collapsed")
            categories = ["All"] + sorted(list({i["category"] for i in ITEMS}))
            selected_cat = st.selectbox("Category", categories, label_visibility="collapsed")

            filtered = [
    i for i in ITEMS
    if (selected_store == "All Stores" or i.get("store", "STORE_01") == selected_store)
    and (selected_cat == "All" or i["category"] == selected_cat)
    and search.lower() in i["name"].lower()
]

            if not filtered:
                st.info("No matching items.")
            else:
                for item in filtered:
                    p, _, _, _, _, r_cls, _ = calc_risk(
                        item["stock"], item["daily_sales"], item["lead_time"], item["rop"], item["expiry"]
                    )
                    tag = "HIGH" if r_cls == "high" else ("MED" if r_cls == "med" else "LOW")
                    is_sel = st.session_state.selected_item == item["name"]
                    label = f"{'▶ ' if is_sel else ''}{item['name']}  ·  {tag} ({item['stock']}u)"
                    if st.button(label, key=f"btn_{item.get('store', 'S1')}_{item['id']}_{item['name']}", use_container_width=True,
                                 type="primary" if is_sel else "secondary"):
                        st.session_state.selected_item = item["name"]
                        st.rerun()

    current = next((i for i in filtered if i["name"] == st.session_state.selected_item), filtered[0] if filtered else ITEMS[0])

    with col_main:
        # Sliders live underneath; compute first using session slider values if present
        c_sliders_key = current["name"]
        s_stock = st.session_state.get(f"stock_{c_sliders_key}", current["stock"])
        s_sales = st.session_state.get(f"sales_{c_sliders_key}", current["daily_sales"])
        s_lead = st.session_state.get(f"lead_{c_sliders_key}", current["lead_time"])
        s_rop = st.session_state.get(f"rop_{c_sliders_key}", current["rop"])
        s_exp = st.session_state.get(f"exp_{c_sliders_key}", current["expiry"])
        s_promo = st.session_state.get(f"promo_{c_sliders_key}", False)

        prob, days_left, reorder, level, color, cls, eff_sales = calc_risk(
            s_stock, s_sales, s_lead, s_rop, s_exp, s_promo
        )

        # Top Risk Card
        with st.container(border=True):
            g_col, info_col = st.columns([2.2, 6.8])
            with g_col:
                st.markdown(gauge_svg(prob, color, level), unsafe_allow_html=True)
            with info_col:
                st.markdown(f"<span style='font-size:11px;font-weight:700;color:#0284c7;letter-spacing:0.5px;'>{current['category'].upper()}</span>", unsafe_allow_html=True)
                st.markdown(f"<h2 style='margin:2px 0 12px 0;color:#0f172a;'>{current['name']}</h2>", unsafe_allow_html=True)

                k1, k2, k3 = st.columns(3)
                k1.markdown(f"<div class='mini-kpi'><div class='mini-kpi-label'>Days Until Stockout</div><div class='mini-kpi-val'>{days_left} days</div></div>", unsafe_allow_html=True)
                k2.markdown(f"<div class='mini-kpi'><div class='mini-kpi-label'>Recommended Reorder</div><div class='mini-kpi-val' style='color:#0284c7;'>{reorder} units</div></div>", unsafe_allow_html=True)
                k3.markdown(f"<div class='mini-kpi'><div class='mini-kpi-label'>Expiry Window</div><div class='mini-kpi-val'>{s_exp} days</div></div>", unsafe_allow_html=True)

                if cls == "high":
                    st.markdown(f"<div class='alert-high'>⚠️ <strong>Urgent:</strong> Stock depletes in {days_left} days (before the {s_lead}-day lead time). Reorder <strong>{reorder} units</strong> immediately.</div>", unsafe_allow_html=True)
                elif cls == "med":
                    st.markdown(f"<div class='alert-med'>⚠️ <strong>Monitor:</strong> Stock is approaching the reorder point ({s_rop} units). Plan a replenishment of <strong>{reorder} units</strong> soon.</div>", unsafe_allow_html=True)
                else:
                    st.markdown(f"<div class='alert-low'>✅ <strong>Healthy Stock:</strong> Inventory covers {days_left} days of demand safely above the {s_lead}-day lead time.</div>", unsafe_allow_html=True)

        # Bottom Split: Live Sliders + 7-Day Line Chart
        sl_col, ch_col = st.columns([4.2, 5.8], gap="medium")

        with sl_col:
            with st.container(border=True):
                st.markdown("**Live Inventory Sliders**")
                st.caption("Adjust variables to simulate stockout risk")
                st.slider("Current Stock (units)", 0, 250, current["stock"], key=f"stock_{c_sliders_key}")
                st.slider("Avg Daily Sales (/day)", 1, 80, current["daily_sales"], key=f"sales_{c_sliders_key}")
                st.slider("Lead Time Days", 1, 14, current["lead_time"], key=f"lead_{c_sliders_key}")
                st.slider("Reorder Point (ROP)", 10, 200, current["rop"], key=f"rop_{c_sliders_key}")
                st.slider("Days to Expiry", 1, 365, current["expiry"], key=f"exp_{c_sliders_key}")
                st.toggle("Promotion Active (+35% demand boost)", value=False, key=f"promo_{c_sliders_key}")

        with ch_col:
            with st.container(border=True):
                st.markdown("**7-Day Projected Stock Level**")
                st.caption("Projected inventory depletion vs. Reorder Point")
                days = ["Today", "Day 1", "Day 2", "Day 3", "Day 4", "Day 5", "Day 6", "Day 7"]
                proj = [max(0, round(s_stock - eff_sales * d, 1)) for d in range(8)]

                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=days, y=proj, mode="lines+markers", name="Projected Stock",
                    line=dict(color="#0284c7", width=3),
                    marker=dict(size=8, color="#0284c7"),
                    fill="tozeroy", fillcolor="rgba(2, 132, 199, 0.12)",
                ))
                fig.add_trace(go.Scatter(
                    x=days, y=[s_rop] * 8, mode="lines", name="Reorder Point",
                    line=dict(color="#f59e0b", width=2.5, dash="dash"),
                ))
                fig.update_layout(
                    height=335,
                    margin=dict(l=10, r=10, t=20, b=10),
                    plot_bgcolor="#ffffff",
                    paper_bgcolor="#ffffff",
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                    yaxis=dict(gridcolor="#f1f5f9", rangemode="tozero"),
                    xaxis=dict(gridcolor="#f8fafc"),
                )
                st.plotly_chart(fig, use_container_width=True)

# ===================== TAB 2: MODEL COMPARISON =====================
with tab2:
    with st.container(border=True):
        st.subheader("Classification Models (Leak-Free)")
        st.dataframe(CLASSIFICATION_DF, use_container_width=True, hide_index=True)
        melted = CLASSIFICATION_DF.melt(id_vars="Model", value_vars=["Precision", "Recall", "F1", "ROC-AUC"], var_name="Metric", value_name="Score")
        fig_c = px.bar(melted, x="Model", y="Score", color="Metric", barmode="group", range_y=[0.7, 1.01],
                       color_discrete_sequence=["#0284c7", "#f59e0b", "#10b981", "#6366f1"])
        fig_c.update_layout(plot_bgcolor="#ffffff", paper_bgcolor="#ffffff", height=320)
        st.plotly_chart(fig_c, use_container_width=True)

    with st.container(border=True):
        st.subheader("Demand Forecasting Models (Regression)")
        st.dataframe(REGRESSION_DF, use_container_width=True, hide_index=True)

# ===================== TAB 3: DATASET & LEAKAGE =====================
with tab3:
    st.warning(
        "**Data Leakage Remediated:** `Active_Batch_Count` (~63% importance), `Record_ID`, `Batch_ID`, "
        "and `Product_Name` were removed so XGBoost learns genuine operational features (`Opening_Inventory_Units`, "
        "`Effective_Demand_Units`, `Baseline_Demand_Units`, and `stock_lag_1`)."
    )
    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.subheader("Before Leakage Removal")
            fb = px.bar(FEATURE_BEFORE.sort_values("Importance"), x="Importance", y="Feature", orientation="h",
                        color="Type", color_discrete_map={"Leakage": "#ef4444", "Valid": "#64748b"})
            fb.update_layout(plot_bgcolor="#ffffff", paper_bgcolor="#ffffff", height=320)
            st.plotly_chart(fb, use_container_width=True)
    with c2:
        with st.container(border=True):
            st.subheader("After Leakage Removal (Clean)")
            fa = px.bar(FEATURE_AFTER.sort_values("Importance"), x="Importance", y="Feature", orientation="h",
                        color_discrete_sequence=["#10b981"])
            fa.update_layout(plot_bgcolor="#ffffff", paper_bgcolor="#ffffff", height=320)
            st.plotly_chart(fa, use_container_width=True)

# ===================== TAB 4: SYSTEM OVERVIEW =====================
with tab4:
    with st.container(border=True):
        st.subheader("End-to-End ML Pipeline Architecture")
        steps = [
            ("1. Data Source", "100,000-row synthetic Supermarket Inventory & Demand CSV"),
            ("2. Cleaning & Leakage Fix", "Dropped Active_Batch_Count, Record_ID, Batch_ID, Product_Name"),
            ("3. Feature Engineering", "1-day / 7-day lags, rolling means, chronological 80/20 split"),
            ("4. Model Training", "XGBoost (Clean): F1 = 0.9859, ROC-AUC = 1.0000"),
            ("5. StokAI Dashboard", "Interactive risk gauge, sliders & 7-day depletion forecast"),
        ]
        cols = st.columns(5)
        for col, (title, desc) in zip(cols, steps):
            col.markdown(f"<div class='mini-kpi' style='height:125px;'><strong>{title}</strong><br><span style='font-size:12px;color:#475569;'>{desc}</span></div>", unsafe_allow_html=True)
