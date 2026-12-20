import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(
    page_title="StokAI Analytics Dashboard",
    page_icon="📈",
    layout="wide",
)

# --- Verified project metrics ---
CLASSIFICATION_DF = pd.DataFrame([
    {"Model": "XGBoost (Clean)", "Accuracy": 0.9990, "Precision": 0.9824, "Recall": 0.9894, "F1": 0.9859, "ROC-AUC": 1.0000, "Time (s)": 1.88, "Note": "Best Overall"},
    {"Model": "Logistic Regression (Clean)", "Accuracy": 0.9928, "Precision": 0.8260, "Recall": 1.0000, "F1": 0.9047, "ROC-AUC": 1.0000, "Time (s)": 5.17, "Note": "100% Recall"},
    {"Model": "Decision Tree (Clean)", "Accuracy": 0.9964, "Precision": 0.9287, "Recall": 0.9681, "F1": 0.9480, "ROC-AUC": 0.9837, "Time (s)": 2.40, "Note": ""},
    {"Model": "Random Forest (Clean)", "Accuracy": 0.9856, "Precision": 0.7415, "Recall": 0.8885, "F1": 0.8084, "ROC-AUC": 0.9942, "Time (s)": 28.52, "Note": ""},
])

REGRESSION_DF = pd.DataFrame([
    {"Model": "Random Forest Regressor", "MAE": 0.005, "RMSE": 0.104, "R2": 0.9999, "Time (s)": 126.44, "Note": "Lowest Error"},
    {"Model": "XGBoost Regressor", "MAE": 0.012, "RMSE": 0.128, "R2": 0.9998, "Time (s)": 2.48, "Note": "51x Faster"},
    {"Model": "Ridge Regression", "MAE": 0.606, "RMSE": 1.362, "R2": 0.9795, "Time (s)": 1.52, "Note": "Linear Baseline"},
])

FEATURE_BEFORE_DF = pd.DataFrame([
    {"Feature": "Active_Batch_Count", "Importance": 0.630, "Type": "Leakage"},
    {"Feature": "Applied_Discount_Percent", "Importance": 0.036, "Type": "Valid"},
    {"Feature": "Effective_Demand_Units", "Importance": 0.018, "Type": "Valid"},
    {"Feature": "Opening_Inventory_Units", "Importance": 0.014, "Type": "Valid"},
    {"Feature": "Batch_ID (S01-P013-B0022)", "Importance": 0.008, "Type": "Leakage"},
    {"Feature": "Record_ID (REC_0022321)", "Importance": 0.007, "Type": "Leakage"},
    {"Feature": "Baseline_Demand_Units", "Importance": 0.005, "Type": "Valid"},
])

FEATURE_AFTER_DF = pd.DataFrame([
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

DEFAULT_PRODUCTS = [
    {"Store_ID": "STORE_03", "Product_ID": "PROD_057", "Product_Name": "Milk 1L", "Opening_Inventory_Units": 28, "Effective_Demand_Units": 32, "Baseline_Demand_Units": 24, "stock_lag_1": 26, "Days_To_Expiry": 3},
    {"Store_ID": "STORE_03", "Product_ID": "PROD_009", "Product_Name": "Whole Wheat Bread", "Opening_Inventory_Units": 45, "Effective_Demand_Units": 30, "Baseline_Demand_Units": 28, "stock_lag_1": 42, "Days_To_Expiry": 2},
    {"Store_ID": "STORE_01", "Product_ID": "PROD_038", "Product_Name": "Greek Yogurt", "Opening_Inventory_Units": 18, "Effective_Demand_Units": 19, "Baseline_Demand_Units": 16, "stock_lag_1": 20, "Days_To_Expiry": 5},
    {"Store_ID": "STORE_02", "Product_ID": "PROD_023", "Product_Name": "Organic Eggs 12pk", "Opening_Inventory_Units": 60, "Effective_Demand_Units": 22, "Baseline_Demand_Units": 20, "stock_lag_1": 58, "Days_To_Expiry": 10},
    {"Store_ID": "STORE_04", "Product_ID": "PROD_063", "Product_Name": "Pasta 500g", "Opening_Inventory_Units": 35, "Effective_Demand_Units": 28, "Baseline_Demand_Units": 25, "stock_lag_1": 34, "Days_To_Expiry": 30},
    {"Store_ID": "STORE_03", "Product_ID": "PROD_069", "Product_Name": "Olive Oil 1L", "Opening_Inventory_Units": 12, "Effective_Demand_Units": 16, "Baseline_Demand_Units": 14, "stock_lag_1": 15, "Days_To_Expiry": 30},
]

@st.cache_data
def load_csv(file):
    df = pd.read_csv(file)
    return df

def estimate_risk(store_id, opening, eff_demand, base_demand, lag1, days_expiry):
    store_boost = 6 if store_id == "STORE_03" else (3 if store_id == "STORE_01" else 0)
    demand_gap = eff_demand - opening
    ratio = (eff_demand / opening) if opening > 0 else 2.5
    trend_pressure = max(0, (eff_demand - base_demand) * 1.4)
    lag_penalty = 10 if lag1 < eff_demand else -5
    expiry_penalty = 8 if days_expiry <= 2 else (3 if days_expiry <= 4 else 0)

    raw_score = (ratio - 0.85) * 85 + demand_gap * 2.1 + trend_pressure + lag_penalty + expiry_penalty + store_boost
    prob = max(1.2, min(99.6, 100.0 / (1.0 + np.exp(-(raw_score - 22.0) / 14.0))))

    pred_sales = round(min(opening + 2, eff_demand * 0.96 + base_demand * 0.04), 1)
    safety_stock = int(np.ceil(base_demand * 0.35))
    reorder = max(0, int(np.ceil(eff_demand + safety_stock - opening)))

    if prob >= 70:
        level, color = "HIGH RISK — Reorder Immediately!", "red"
    elif prob >= 30:
        level, color = "MEDIUM RISK — Monitor Closely", "orange"
    else:
        level, color = "LOW RISK — Stock OK", "green"

    return round(prob, 1), pred_sales, safety_stock, reorder, level, color

# --- Sidebar ---
st.sidebar.title("📈 StokAI Analytics")
st.sidebar.caption("Stokta Tükenme Riskini Önceden Tahmin Etme ve Talep Tahmini")

uploaded_file = st.sidebar.file_uploader("Upload inventory_management.csv", type=["csv"])
if uploaded_file is not None:
    df_data = load_csv(uploaded_file)
    st.sidebar.success(f"Loaded {len(df_data):,} rows")
else:
    df_data = pd.DataFrame(DEFAULT_PRODUCTS)
    st.sidebar.info("Using 6 sample products. Upload your CSV to list all items.")

st.sidebar.divider()
st.sidebar.markdown("""
**Chronological 80/20 Split**
- Train rows: `67,080`
- Test rows: `16,512`
- Cutoff date: `2025-07-21`
""")

# --- Header & KPI Cards ---
st.title("Supply Chain & Stockout Prediction")
k1, k2, k3, k4 = st.columns(4)
k1.metric("Best Classifier", "XGBoost (Clean)", "F1: 0.9859 | AUC: 1.0000")
k2.metric("Best Regressor", "XGBoost Regressor", "R²: 0.9998 | MAE: 0.012")
k3.metric("Dataset Split (80/20)", "83,592 Rows", "67,080 Train / 16,512 Test")
k4.metric("Leakage Remediated", "4 Cols Dropped", "Active_Batch_Count, IDs")

st.divider()

# --- Tabs ---
tab1, tab2, tab3 = st.tabs(["🎛️ Live Risk Simulator", "📊 Model Comparison", "🛡️ Leakage & Features"])

with tab1:
    left, right = st.columns([5, 7], gap="large")

    with left:
        st.subheader("Item Risk Simulator")

        stores = sorted(df_data["Store_ID"].dropna().unique().tolist()) if "Store_ID" in df_data.columns else ["STORE_01"]
        selected_store = st.selectbox("Store ID", stores)

        store_df = df_data[df_data["Store_ID"] == selected_store] if "Store_ID" in df_data.columns else df_data
        if "Product_Name" in store_df.columns and "Product_ID" in store_df.columns:
            store_df = store_df.copy()
            store_df["__label"] = store_df["Product_Name"].astype(str) + " (" + store_df["Product_ID"].astype(str) + ")"
            labels = sorted(store_df["__label"].unique().tolist())
            selected_label = st.selectbox("Product (Search or Select)", labels)
            row = store_df[store_df["__label"] == selected_label].iloc[-1]
        elif "Product_ID" in store_df.columns:
            ids = sorted(store_df["Product_ID"].astype(str).unique().tolist())
            selected_label = st.selectbox("Product ID", ids)
            row = store_df[store_df["Product_ID"].astype(str) == selected_label].iloc[-1]
        else:
            row = store_df.iloc[0]
            selected_label = "Selected Item"

        def safe_int(col, default, min_v=0, max_v=100):
            try:
                val = int(round(float(row[col])))
                return max(min_v, min(max_v, val))
            except Exception:
                return default

        opening = st.slider("Opening Inventory Units", 0, 100, safe_int("Opening_Inventory_Units", 28))
        eff_demand = st.slider("Effective Demand Units", 0, 80, safe_int("Effective_Demand_Units", 32, 0, 80))
        base_demand = st.slider("Baseline Demand Units", 0, 80, safe_int("Baseline_Demand_Units", 24, 0, 80))
        lag1 = st.slider("Yesterday's Closing Stock (stock_lag_1)", 0, 100, safe_int("stock_lag_1", 26))
        days_expiry = st.slider("Days to Expiry", 1, 30, safe_int("Days_To_Expiry", 3, 1, 30))

    with right:
        prob, pred_sales, safety_stock, reorder, level, color = estimate_risk(
            selected_store, opening, eff_demand, base_demand, lag1, days_expiry
        )
        st.subheader(f"Predicted Stockout Risk — {selected_label}")

        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=prob,
            number={"suffix": "%"},
            title={"text": level, "font": {"size": 16, "color": color}},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": color},
                "steps": [
                    {"range": [0, 30], "color": "rgba(16, 185, 129, 0.2)"},
                    {"range": [30, 70], "color": "rgba(245, 158, 11, 0.2)"},
                    {"range": [70, 100], "color": "rgba(244, 63, 94, 0.2)"},
                ],
            },
        ))
        fig_gauge.update_layout(height=250, margin=dict(l=20, r=20, t=50, b=10))
        st.plotly_chart(fig_gauge, use_container_width=True)

        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted Daily Sales", f"{pred_sales} units")
        m2.metric("Safety Stock Target", f"{safety_stock} units")
        m3.metric("Recommended Reorder", f"{reorder} units")

        proj_df = pd.DataFrame({
            "Metric": ["Opening Stock", "Effective Demand", "Predicted Sales", "Rec. Reorder"],
            "Units": [opening, eff_demand, min(opening, eff_demand), reorder],
        })
        fig_bar = px.bar(
            proj_df, x="Metric", y="Units", color="Metric",
            color_discrete_sequence=["#3b82f6", "#f59e0b", "#10b981", "#f43f5e"],
            title="Inventory vs. Demand & Reorder Projection",
        )
        fig_bar.update_layout(showlegend=False, height=280)
        st.plotly_chart(fig_bar, use_container_width=True)

with tab2:
    st.subheader("Classification Models (Leak-Free)")
    st.caption("Source: outputs/07_clean_model_comparison.csv | Target: Out_Of_Stock_Flag")
    st.dataframe(CLASSIFICATION_DF, use_container_width=True, hide_index=True)

    melted = CLASSIFICATION_DF.melt(
        id_vars="Model", value_vars=["Precision", "Recall", "F1", "ROC-AUC"],
        var_name="Metric", value_name="Score"
    )
    fig_cls = px.bar(melted, x="Model", y="Score", color="Metric", barmode="group", range_y=[0.7, 1.01])
    st.plotly_chart(fig_cls, use_container_width=True)

    st.divider()
    st.subheader("Demand Forecasting (Regression)")
    st.caption("Source: outputs/09_regression_comparison.csv | Target: Actual_Sales_Units")
    st.dataframe(REGRESSION_DF, use_container_width=True, hide_index=True)

    fig_reg = px.bar(
        REGRESSION_DF, y="Model", x="Time (s)", orientation="h", color="Model",
        title="Training Time (s) — XGBoost is ~51x faster than Random Forest"
    )
    fig_reg.update_layout(showlegend=False, height=280)
    st.plotly_chart(fig_reg, use_container_width=True)

with tab3:
    st.warning(
        "**Why Data Leakage Removal Mattered:** Initially, `Active_Batch_Count` accounted for **~63%** "
        "of feature importance alongside unique row IDs (`Record_ID`, `Batch_ID`). Removing those 4 columns "
        "forced XGBoost to learn genuine operational signals: `Opening_Inventory_Units` (~49%), "
        "`Effective_Demand_Units` (~26%), `Baseline_Demand_Units` (~13%), and `stock_lag_1` (~2.5%)."
    )
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Before Leakage Removal")
        fig_b = px.bar(
            FEATURE_BEFORE_DF.sort_values("Importance"), x="Importance", y="Feature",
            orientation="h", color="Type",
            color_discrete_map={"Leakage": "#f43f5e", "Valid": "#64748b"},
        )
        st.plotly_chart(fig_b, use_container_width=True)
    with c2:
        st.subheader("After Leakage Removal (Clean)")
        fig_a = px.bar(
            FEATURE_AFTER_DF.sort_values("Importance"), x="Importance", y="Feature",
            orientation="h", color_discrete_sequence=["#10b981"],
        )
        st.plotly_chart(fig_a, use_container_width=True)