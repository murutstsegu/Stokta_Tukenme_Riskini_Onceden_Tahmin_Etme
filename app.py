import os
import streamlit as st
import joblib
import collections
import sklearn.compose._column_transformer as _ct

# The model was saved with scikit-learn 1.6.1; newer versions lack this class
if not hasattr(_ct, "_RemainderColsList"):
    class _RemainderColsList(collections.UserList):
        pass
    _ct._RemainderColsList = _RemainderColsList
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(
    page_title="StokAI — Stockout Risk Dashboard",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# --- Özel CSS (Temiz StokAI Analitik Paneli Tasarımı) ---
st.markdown("""
<style>
    .stApp { background-color: #f8fafc; }
    .block-container { padding-top: 4rem; padding-bottom: 2rem; max-width: 1400px; }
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
    /* Üst sağ köşe Türkçe / English hap anahtar */
    div[data-testid="stSegmentedControl"] {
        display: flex;
        justify-content: flex-end;
        margin-bottom: 10px;
    }
    div[data-testid="stSegmentedControl"] [role="radiogroup"] {
        background: #ffffff;
        border: 1px solid #cbd5e1;
        border-radius: 999px;
        padding: 2px;
        overflow: hidden;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.06);
    }
    div[data-testid="stSegmentedControl"] button {
        border: none !important;
        border-radius: 999px !important;
        padding: 5px 16px !important;
        font-weight: 600 !important;
        font-size: 13px !important;
        color: #0f3d4c !important;
        background: transparent !important;
    }
    div[data-testid="stSegmentedControl"] button[aria-pressed="true"],
    div[data-testid="stSegmentedControl"] button[kind="segmented_controlActive"] {
        background: #0d475a !important;
        color: #ffffff !important;
    }
</style>
""", unsafe_allow_html=True)

# --- Dil Sözlüğü (Türkçe / English) ---
TEXT = {
    "tr": {
        "brand_title": "Stokta Tükenme Riski Tahmin Paneli",
        "brand_sub": "XGBoost (Temiz) Stokta Tükenme Riski ve Talep Tahmini",
        "pill_dataset": "Veri Seti:",
        "pill_dataset_val": "100 Bin Satır",
        "pill_model": "En İyi Model:",
        "pill_model_val": "XGBoost F1 0.9859",
        "pill_roc": "ROC-AUC:",
        "pill_roc_val": "1.0000",
        "tabs": [
            "1. Ürün Risk Tahmini",
            "2. Model Karşılaştırması",
            "3. Veri Seti ve Sızıntı",
            "4. Sistem Genel Bakış",
        ],
        "sidebar_header": "Tam Veri Setini Yükle",
        "upload_label": "inventory_management.csv dosyasını yükleyin",
        "upload_ok": "Yüklenen dosyadan {n:,} satır okundu",
        "repo_ok": "Depodan {n:,} satır yüklendi",
        "sample_info": "Veri bulunamadı. inventory_management.csv dosyasını yükleyin.",
        "model_ok": "Model aktif: XGBoost (Temiz) pipeline",
        "model_warn": "Yedek risk formülü aktif (JSON model dosyaları eksik veya yüklenemedi).",
        "selector_title": "**ÜRÜN SEÇİCİ**",
        "item_count": "{n} ürün",
        "search_ph": "Ürün adı ara...",
        "all_stores": "Tüm Mağazalar",
        "all_cats": "Tümü",
        "no_match": "Eşleşen ürün bulunamadı.",
        "tag_high": "YÜKSEK",
        "tag_med": "ORTA",
        "tag_low": "DÜŞÜK",
        "unit_short": "ad.",
        "risk_high": "YÜKSEK RİSK",
        "risk_med": "ORTA RİSK",
        "risk_low": "DÜŞÜK RİSK",
        "gauge_sub": "TÜKENME RİSKİ",
        "days_left": "Tükenmeye Kalan Süre",
        "days_unit": "{n} gün",
        "order_qty": "Önerilen Sipariş",
        "order_unit": "{n} adet",
        "expiry_lbl": "Son Kullanma Süresi",
        "alert_high": "⚠️ <strong>Acil:</strong> Stok {days} gün içinde tükenecek ({lead} günlük tedarik süresinden önce). Hemen <strong>{qty} adet</strong> sipariş verin.",
        "alert_med": "⚠️ <strong>İzle:</strong> Stok yeniden sipariş noktasına ({rop} adet) yaklaşıyor. Yakın zamanda <strong>{qty} adet</strong> ikmal planlayın.",
        "alert_low": "✅ <strong>Sağlıklı Stok:</strong> Envanter {days} günlük talebi güvenle karşılıyor ({lead} günlük tedarik süresinin üzerinde).",
        "sim_title": "**Canlı Envanter Ayarları**",
        "sim_sub": "Stokta tükenme riskini simüle etmek için değişkenleri ayarlayın",
        "sl_stock": "Mevcut Stok (adet)",
        "sl_sales": "Ortalama Günlük Satış (/gün)",
        "sl_lead": "Tedarik Süresi (gün)",
        "sl_rop": "Yeniden Sipariş Noktası (ROP)",
        "sl_exp": "Son Kullanma Süresine Kalan (gün)",
        "tg_promo": "Aktif Kampanya (+%35 talep artışı)",
        "chart_title": "**7 Günlük Tahmini Stok Seviyesi**",
        "chart_sub": "Tahmini envanter erimesi ve yeniden sipariş noktası",
        "days_axis": ["Bugün", "1. Gün", "2. Gün", "3. Gün", "4. Gün", "5. Gün", "6. Gün", "7. Gün"],
        "proj_name": "Tahmini Stok",
        "rop_name": "Yeniden Sipariş Noktası",
        "cls_title": "Sınıflandırma Modelleri (Veri Sızıntısından Arındırılmış)",
        "reg_title": "Talep Tahmini Modelleri (Regresyon)",
        "metric_var": "Metrik",
        "score_var": "Skor",
        "cls_cols": {
            "Model": "Model",
            "Accuracy": "Doğruluk (Accuracy)",
            "Precision": "Kesinlik (Precision)",
            "Recall": "Duyarlılık (Recall)",
            "F1": "F1-Skoru",
            "ROC": "ROC-AUC",
            "Time": "Süre (sn)",
        },
        "cls_models": {
            "xgb": "XGBoost (Temiz)",
            "lr": "Lojistik Regresyon (Temiz)",
            "dt": "Karar Ağacı (Temiz)",
            "rf": "Rastgele Orman (Temiz)",
        },
        "reg_cols": {
            "Model": "Model",
            "MAE": "MAE",
            "RMSE": "RMSE",
            "R2": "R²",
            "Time": "Süre (sn)",
        },
        "reg_models": {
            "rf": "Random Forest Regressor",
            "xgb": "XGBoost Regressor",
            "ridge": "Ridge Regression",
        },
        "leak_warn": (
            "**Veri Sızıntısı Giderildi:** `Active_Batch_Count` (~%63 önem), `Record_ID`, `Batch_ID` "
            "ve `Product_Name` sütunları çıkarılarak XGBoost modelinin gerçek operasyonel özellikleri öğrenmesi sağlandı "
            "(`Opening_Inventory_Units`, `Effective_Demand_Units`, `Baseline_Demand_Units` ve `stock_lag_1`)."
        ),
        "before_title": "Sızıntı Temizliği Öncesi",
        "after_title": "Sızıntı Temizliği Sonrası (Temiz)",
        "feat_col": "Özellik",
        "imp_col": "Önem",
        "type_col": "Tür",
        "leak_type": "Veri Sızıntısı",
        "valid_type": "Geçerli",
        "arch_title": "Uçtan Uca Makine Öğrenmesi Akış Mimarisi",
        "steps": [
            ("1. Veri Kaynağı", "100.000 satırlık sentetik Süpermarket Envanter ve Talep CSV veri seti"),
            ("2. Temizlik ve Sızıntı", "Active_Batch_Count, Record_ID, Batch_ID ve Product_Name çıkarıldı"),
            ("3. Özellik Mühendisliği", "1/7 günlük gecikmeler, hareketli ortalamalar, kronolojik %80/%20 ayrım"),
            ("4. Model Eğitimi", "XGBoost (Temiz): F1 = 0.9859, ROC-AUC = 1.0000"),
            ("5. StokAI Paneli", "Etkileşimli risk göstergesi, kaydırıcılar ve 7 günlük stok tahmini"),
        ],
        "cat_map": {
            "Süt Ürünleri": "Süt Ürünleri",
            "Fırın": "Fırın",
            "Tahıl ve Makarna": "Tahıl ve Makarna",
            "İçecek": "İçecek",
            "Kiler": "Kiler",
            "Dondurulmuş": "Dondurulmuş",
            "Genel": "Genel",
        },
        "default_names": {
            "PROD_057": "Tam Yağlı Süt 1L",
            "PROD_038": "Süzme Yoğurt 500g",
            "PROD_041": "Eski Kaşar Peyniri 400g",
            "PROD_009": "Tam Buğday Ekmeği",
            "PROD_012": "Tereyağlı Kruvasan 4'lü",
            "PROD_071": "Basmati Pirinç 2kg",
            "PROD_063": "Spagetti No.5 500g",
            "PROD_082": "Maden Suyu 6'lı",
            "PROD_089": "Portakal Suyu 1L",
            "PROD_069": "Sızma Zeytinyağı 1L",
            "PROD_095": "Organik Bal 500g",
            "PROD_104": "Dondurulmuş Orman Meyveleri 500g",
        },
    },
    "en": {
        "brand_title": "Stockout Risk Prediction Dashboard",
        "brand_sub": "XGBoost (Clean) Stockout Risk & Demand Forecasting",
        "pill_dataset": "Dataset:",
        "pill_dataset_val": "100K Rows",
        "pill_model": "Best Model:",
        "pill_model_val": "XGBoost F1 0.9859",
        "pill_roc": "ROC-AUC:",
        "pill_roc_val": "1.0000",
        "tabs": [
            "1. Product Risk Prediction",
            "2. Model Comparison",
            "3. Dataset & Leakage",
            "4. System Overview",
        ],
        "sidebar_header": "Upload Full Dataset",
        "upload_label": "Upload inventory_management.csv",
        "upload_ok": "Loaded {n:,} rows from uploaded file",
        "repo_ok": "Loaded {n:,} rows from repository",
        "sample_info": "No data found. Upload inventory_management.csv.",
        "model_ok": "Model active: XGBoost (Clean) pipeline",
        "model_warn": "Fallback risk formula active (JSON model artifacts missing or failed to load).",
        "selector_title": "**PRODUCT SELECTOR**",
        "item_count": "{n} items",
        "search_ph": "Search product name...",
        "all_stores": "All Stores",
        "all_cats": "All",
        "no_match": "No matching products found.",
        "tag_high": "HIGH",
        "tag_med": "MED",
        "tag_low": "LOW",
        "unit_short": "u.",
        "risk_high": "HIGH RISK",
        "risk_med": "MEDIUM RISK",
        "risk_low": "LOW RISK",
        "gauge_sub": "STOCKOUT RISK",
        "days_left": "Days Until Stockout",
        "days_unit": "{n} days",
        "order_qty": "Recommended Order",
        "order_unit": "{n} units",
        "expiry_lbl": "Shelf Life Remaining",
        "alert_high": "⚠️ <strong>Urgent:</strong> Stock will run out in {days} days (before the {lead}-day lead time). Reorder <strong>{qty} units</strong> immediately.",
        "alert_med": "⚠️ <strong>Monitor:</strong> Stock is approaching the reorder point ({rop} units). Plan a <strong>{qty}-unit</strong> replenishment soon.",
        "alert_low": "✅ <strong>Healthy Stock:</strong> Inventory safely covers {days} days of demand (above the {lead}-day lead time).",
        "sim_title": "**Live Inventory Controls**",
        "sim_sub": "Adjust variables to simulate stockout risk",
        "sl_stock": "Current Stock (units)",
        "sl_sales": "Avg. Daily Sales (/day)",
        "sl_lead": "Lead Time (days)",
        "sl_rop": "Reorder Point (ROP)",
        "sl_exp": "Days to Expiry",
        "tg_promo": "Active Promotion (+35% demand)",
        "chart_title": "**7-Day Projected Stock Level**",
        "chart_sub": "Projected inventory depletion and reorder point",
        "days_axis": ["Today", "Day 1", "Day 2", "Day 3", "Day 4", "Day 5", "Day 6", "Day 7"],
        "proj_name": "Projected Stock",
        "rop_name": "Reorder Point",
        "cls_title": "Classification Models (Leakage-Free)",
        "reg_title": "Demand Forecasting Models (Regression)",
        "metric_var": "Metric",
        "score_var": "Score",
        "cls_cols": {
            "Model": "Model",
            "Accuracy": "Accuracy",
            "Precision": "Precision",
            "Recall": "Recall",
            "F1": "F1-Score",
            "ROC": "ROC-AUC",
            "Time": "Time (s)",
        },
        "cls_models": {
            "xgb": "XGBoost (Clean)",
            "lr": "Logistic Regression (Clean)",
            "dt": "Decision Tree (Clean)",
            "rf": "Random Forest (Clean)",
        },
        "reg_cols": {
            "Model": "Model",
            "MAE": "MAE",
            "RMSE": "RMSE",
            "R2": "R²",
            "Time": "Time (s)",
        },
        "reg_models": {
            "rf": "Random Forest Regressor",
            "xgb": "XGBoost Regressor",
            "ridge": "Ridge Regression",
        },
        "leak_warn": (
            "**Data Leakage Removed:** Dropping `Active_Batch_Count` (~63% importance), `Record_ID`, `Batch_ID`, "
            "and `Product_Name` forced XGBoost to learn real operational signals "
            "(`Opening_Inventory_Units`, `Effective_Demand_Units`, `Baseline_Demand_Units`, and `stock_lag_1`)."
        ),
        "before_title": "Before Leakage Removal",
        "after_title": "After Leakage Removal (Clean)",
        "feat_col": "Feature",
        "imp_col": "Importance",
        "type_col": "Type",
        "leak_type": "Data Leakage",
        "valid_type": "Valid",
        "arch_title": "End-to-End Machine Learning Pipeline",
        "steps": [
            ("1. Data Source", "100,000-row synthetic Supermarket Inventory & Demand CSV dataset"),
            ("2. Cleaning & Leakage", "Removed Active_Batch_Count, Record_ID, Batch_ID, and Product_Name"),
            ("3. Feature Engineering", "1/7-day lags, rolling averages, chronological 80/20 split"),
            ("4. Model Training", "XGBoost (Clean): F1 = 0.9859, ROC-AUC = 1.0000"),
            ("5. StokAI Dashboard", "Interactive risk gauge, sliders, and 7-day stock projection"),
        ],
        "cat_map": {
            "Süt Ürünleri": "Dairy",
            "Fırın": "Bakery",
            "Tahıl ve Makarna": "Grains & Pasta",
            "İçecek": "Beverages",
            "Kiler": "Pantry",
            "Dondurulmuş": "Frozen",
            "Genel": "General",
        },
        "default_names": {
            "PROD_057": "Whole Milk 1L",
            "PROD_038": "Greek Yogurt 500g",
            "PROD_041": "Aged Kashar Cheese 400g",
            "PROD_009": "Whole Wheat Bread",
            "PROD_012": "Butter Croissants 4-Pack",
            "PROD_071": "Basmati Rice 2kg",
            "PROD_063": "Spaghetti No.5 500g",
            "PROD_082": "Sparkling Water 6-Pack",
            "PROD_089": "Orange Juice 1L",
            "PROD_069": "Extra Virgin Olive Oil 1L",
            "PROD_095": "Organic Honey 500g",
            "PROD_104": "Frozen Berries 500g",
        },
    },
}

# --- Üst Sağ Köşe Dil Anahtarı (Türkçe | English) ---
_, top_lang_col = st.columns([9.5, 2.5])
with top_lang_col:
    try:
        lang_choice = st.segmented_control(
            "Language",
            options=["Türkçe", "English"],
            default="Türkçe",
            label_visibility="collapsed",
            key="lang_toggle",
        )
    except AttributeError:
        lang_choice = st.radio(
            "Language",
            options=["Türkçe", "English"],
            index=0,
            horizontal=True,
            label_visibility="collapsed",
            key="lang_toggle",
        )

lang = "en" if lang_choice == "English" else "tr"
T = TEXT[lang]

def localize_item(item):
    out = dict(item)
    out["category"] = item["category"].title()
    return out

def get_classification_df():
    c = T["cls_cols"]
    m = T["cls_models"]
    return pd.DataFrame([
        {c["Model"]: m["xgb"], c["Accuracy"]: 0.9990, c["Precision"]: 0.9824, c["Recall"]: 0.9894, c["F1"]: 0.9859, c["ROC"]: 1.0000, c["Time"]: 1.88},
        {c["Model"]: m["lr"], c["Accuracy"]: 0.9928, c["Precision"]: 0.8260, c["Recall"]: 1.0000, c["F1"]: 0.9047, c["ROC"]: 1.0000, c["Time"]: 5.17},
        {c["Model"]: m["dt"], c["Accuracy"]: 0.9964, c["Precision"]: 0.9287, c["Recall"]: 0.9681, c["F1"]: 0.9480, c["ROC"]: 0.9837, c["Time"]: 2.40},
        {c["Model"]: m["rf"], c["Accuracy"]: 0.9856, c["Precision"]: 0.7415, c["Recall"]: 0.8885, c["F1"]: 0.8084, c["ROC"]: 0.9942, c["Time"]: 28.52},
    ])

def get_regression_df():
    c = T["reg_cols"]
    m = T["reg_models"]
    return pd.DataFrame([
        {c["Model"]: m["rf"], c["MAE"]: 0.005, c["RMSE"]: 0.104, c["R2"]: 0.9999, c["Time"]: 126.44},
        {c["Model"]: m["xgb"], c["MAE"]: 0.012, c["RMSE"]: 0.128, c["R2"]: 0.9998, c["Time"]: 2.48},
        {c["Model"]: m["ridge"], c["MAE"]: 0.606, c["RMSE"]: 1.362, c["R2"]: 0.9795, c["Time"]: 1.52},
    ])

def get_feature_before_df():
    f, i, ty = T["feat_col"], T["imp_col"], T["type_col"]
    lk, vl = T["leak_type"], T["valid_type"]
    return pd.DataFrame([
        {f: "Active_Batch_Count", i: 0.630, ty: lk},
        {f: "Applied_Discount_Percent", i: 0.036, ty: vl},
        {f: "Effective_Demand_Units", i: 0.018, ty: vl},
        {f: "Opening_Inventory_Units", i: 0.014, ty: vl},
        {f: "Batch_ID", i: 0.008, ty: lk},
        {f: "Record_ID", i: 0.007, ty: lk},
        {f: "Baseline_Demand_Units", i: 0.005, ty: vl},
    ])

def get_feature_after_df():
    f, i = T["feat_col"], T["imp_col"]
    return pd.DataFrame([
        {f: "Opening_Inventory_Units", i: 0.490},
        {f: "Effective_Demand_Units", i: 0.260},
        {f: "Baseline_Demand_Units", i: 0.130},
        {f: "stock_lag_1", i: 0.025},
        {f: "Received_Inventory_Units", i: 0.008},
        {f: "Product_ID (PROD_057)", i: 0.007},
        {f: "Expiring_Today_Units", i: 0.006},
        {f: "Store_ID (STORE_03)", i: 0.005},
        {f: "Days_To_Expiry", i: 0.004},
    ])

MODEL_PATH = os.path.join("models", "xgboost_clean.pkl")

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)  # full pipeline: scaler + one-hot + XGBoost

try:
    MODEL = load_model()
except Exception as e:
    st.error(f"Model could not be loaded ({MODEL_PATH}): {e}")
    st.stop()

def predict_probs(rows):
    X = pd.DataFrame(rows)[list(MODEL.feature_names_in_)]
    for c in ["Product_ID", "Category", "Store_ID", "Day_Of_Week"]:
        X[c] = X[c].astype(str)
    return [int(round(float(p) * 100)) for p in MODEL.predict_proba(X)[:, 1]]

def classify(prob):
    if prob >= 70:
        return T["risk_high"], "#ef4444", "high"
    if prob >= 35:
        return T["risk_med"], "#f59e0b", "med"
    return T["risk_low"], "#10b981", "low"

def calc_risk(item, stock, daily_sales, lead_time, rop, expiry, promo):
    row = dict(item["features"])
    # Override the real data only when the user actually moves a control
    for key, col, val in [("stock", "Opening_Inventory_Units", stock),
                          ("daily_sales", "Effective_Demand_Units", daily_sales),
                          ("lead_time", "Delivery_Lead_Time_Days", lead_time),
                          ("expiry", "Days_To_Expiry", expiry)]:
        if val != item[key]:
            row[col] = val
    demand = row["Effective_Demand_Units"]
    if promo != item["promo"]:
        row["Promotion_Active"] = int(promo)
        if promo:
            demand *= 1.35
            row["Effective_Demand_Units"] = demand
    prob = predict_probs([row])[0]
    days_left = round(stock / demand, 1) if demand > 0 else 99.0
    reorder = max(0, int(round(rop + demand * lead_time * 2 - stock)))
    return (prob, days_left, reorder, *classify(prob), demand)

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
        <text x="70" y="86" text-anchor="middle" font-size="8.5" font-weight="700" fill="#64748b">{T["gauge_sub"]}</text>
      </svg>
      <div style="background:{badge_bg};color:{color};font-size:11px;font-weight:700;padding:4px 12px;border-radius:999px;margin-top:-6px;">
        ● {level}
      </div>
    </div>
    """

# --- Üst Marka Başlığı ---
st.markdown(f"""
<div class="top-header">
  <div class="brand-wrap">
    <div class="brand-icon">📦</div>
    <div>
      <p class="brand-title">{T["brand_title"]}</p>
      <p class="brand-sub">{T["brand_sub"]}</p>
    </div>
  </div>
  <div class="badge-row">
    <span class="pill">● {T["pill_dataset"]} <strong>{T["pill_dataset_val"]}</strong></span>
    <span class="pill pill-blue">● {T["pill_model"]} <strong>{T["pill_model_val"]}</strong></span>
    <span class="pill pill-green">● {T["pill_roc"]} <strong>{T["pill_roc_val"]}</strong></span>
  </div>
</div>
""", unsafe_allow_html=True)

st.caption(T["model_ok"])

@st.cache_data
def load_items_from_df(raw_df):
    # Same feature engineering as the training notebook
    df = raw_df.copy()
    df["Date"] = pd.to_datetime(df["Date"], format="mixed")
    keys = ["Store_ID", "Product_ID"]
    df = df.sort_values(keys + ["Date"])
    grp = df.groupby(keys)
    df["sales_lag_1"] = grp["Actual_Sales_Units"].shift(1)
    df["sales_lag_7"] = grp["Actual_Sales_Units"].shift(7)
    df["sales_roll_mean_7"] = grp["Actual_Sales_Units"].transform(lambda x: x.shift(1).rolling(7).mean())
    df["sales_roll_std_7"] = grp["Actual_Sales_Units"].transform(lambda x: x.shift(1).rolling(7).std())
    df["stock_lag_1"] = grp["Closing_Inventory_Units"].shift(1)
    df["stockout_lag_1"] = grp["Out_Of_Stock_Flag"].shift(1)
    df["day_of_week"] = df["Date"].dt.dayofweek
    df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)
    df["month"] = df["Date"].dt.month
    latest = df.dropna().groupby(keys).tail(1)

    items = []
    for r in latest.to_dict("records"):
        lead = int(round(r["Delivery_Lead_Time_Days"]))
        sales = int(round(r["Effective_Demand_Units"]))
        items.append({
            "id": str(r["Product_ID"]), "store": str(r["Store_ID"]),
            "name": str(r["Product_Name"]), "category": str(r["Category"]),
            "stock": int(round(r["Opening_Inventory_Units"])),
            "daily_sales": sales, "lead_time": lead,
            "rop": int(round(r["Effective_Demand_Units"] * lead)),
            "expiry": int(round(r["Days_To_Expiry"])),
            "promo": bool(r["Promotion_Active"]),
            "features": r,
        })
    return items

with st.sidebar:
    st.header(T["sidebar_header"])
    uploaded = st.file_uploader(T["upload_label"], type=["csv"])
    if uploaded is not None:
        raw_df = pd.read_csv(uploaded)
        st.success(T["upload_ok"].format(n=len(raw_df)))
        RAW_ITEMS = load_items_from_df(raw_df)
    elif os.path.exists("data/inventory_management.csv"):
        raw_df = pd.read_csv("data/inventory_management.csv")
        st.success(T["repo_ok"].format(n=len(raw_df)))
        RAW_ITEMS = load_items_from_df(raw_df)
    else:
        RAW_ITEMS = []
        st.info(T["sample_info"])

if not RAW_ITEMS:
    st.warning(T["sample_info"])
    uploaded_main = st.file_uploader(T["upload_label"], type=["csv"], key="main_upload")
    if uploaded_main is None:
        st.stop()
    RAW_ITEMS = load_items_from_df(pd.read_csv(uploaded_main))

ITEMS = [localize_item(i) for i in RAW_ITEMS]

# --- Oturum Durumu ---
if "selected_item_id" not in st.session_state:
    st.session_state.selected_item_id = (ITEMS[0]["store"], ITEMS[0]["id"])

# --- 4 Sekmeli Menü ---
tab1, tab2, tab3, tab4 = st.tabs(T["tabs"])

# ===================== SEKME 1: ÜRÜN RİSK TAHMİNİ =====================
with tab1:
    col_sel, col_main = st.columns([3.3, 8.7], gap="large")

    with col_sel:
        with st.container(border=True):
            c_top1, c_top2 = st.columns([3, 1])
            c_top1.markdown(T["selector_title"])
            c_top2.caption(T["item_count"].format(n=len(ITEMS)))

            search = st.text_input("Ara", placeholder=T["search_ph"], label_visibility="collapsed")
            stores = [T["all_stores"]] + sorted(list({i.get("store", "STORE_01") for i in ITEMS}))
            selected_store = st.selectbox("Mağaza", stores, label_visibility="collapsed")
            categories = [T["all_cats"]] + sorted(list({i["category"] for i in ITEMS}))
            selected_cat = st.selectbox("Kategori", categories, label_visibility="collapsed")

            filtered = [
                i for i in ITEMS
                if (selected_store == T["all_stores"] or i.get("store", "STORE_01") == selected_store)
                and (selected_cat == T["all_cats"] or i["category"] == selected_cat)
                and search.lower() in i["name"].lower()
            ]

            if not filtered:
                st.info(T["no_match"])
            else:
                list_probs = predict_probs([i["features"] for i in filtered])
                for item, p in zip(filtered, list_probs):
                    r_cls = classify(p)[2]
                    tag = T["tag_high"] if r_cls == "high" else (T["tag_med"] if r_cls == "med" else T["tag_low"])
                    is_sel = st.session_state.selected_item_id == (item["store"], item["id"])
                    label = f"{'▶ ' if is_sel else ''}{item['name']}  ·  {item['store']}  ·  {tag} ({item['stock']} {T['unit_short']})"
                    if st.button(
                        label,
                        key=f"btn_{item.get('store', 'S1')}_{item['id']}_{item['name']}",
                        use_container_width=True,
                        type="primary" if is_sel else "secondary",
                    ):
                        st.session_state.selected_item_id = (item["store"], item["id"])
                        st.rerun()

    current = next(
        (i for i in filtered if (i["store"], i["id"]) == st.session_state.selected_item_id),
        filtered[0] if filtered else ITEMS[0],
    )

    with col_main:
        c_sliders_key = f"{current.get('store', 'S1')}_{current['id']}"
        s_stock = st.session_state.get(f"stock_{c_sliders_key}", current["stock"])
        s_sales = st.session_state.get(f"sales_{c_sliders_key}", current["daily_sales"])
        s_lead = st.session_state.get(f"lead_{c_sliders_key}", current["lead_time"])
        s_rop = st.session_state.get(f"rop_{c_sliders_key}", current["rop"])
        s_exp = st.session_state.get(f"exp_{c_sliders_key}", current["expiry"])
        s_promo = st.session_state.get(f"promo_{c_sliders_key}", current["promo"])

        prob, days_left, reorder, level, color, cls, eff_sales = calc_risk(
            current, s_stock, s_sales, s_lead, s_rop, s_exp, s_promo
        )

        # Üst Risk Kartı
        with st.container(border=True):
            g_col, info_col = st.columns([2.2, 6.8])
            with g_col:
                st.markdown(gauge_svg(prob, color, level), unsafe_allow_html=True)
            with info_col:
                st.markdown(f"<span style='font-size:11px;font-weight:700;color:#0284c7;letter-spacing:0.5px;'>{current['category'].upper()}</span>", unsafe_allow_html=True)
                st.markdown(f"<h2 style='margin:2px 0 12px 0;color:#0f172a;'>{current['name']}</h2>", unsafe_allow_html=True)

                k1, k2, k3 = st.columns(3)
                k1.markdown(f"<div class='mini-kpi'><div class='mini-kpi-label'>{T['days_left']}</div><div class='mini-kpi-val'>{T['days_unit'].format(n=days_left)}</div></div>", unsafe_allow_html=True)
                k2.markdown(f"<div class='mini-kpi'><div class='mini-kpi-label'>{T['order_qty']}</div><div class='mini-kpi-val' style='color:#0284c7;'>{T['order_unit'].format(n=reorder)}</div></div>", unsafe_allow_html=True)
                k3.markdown(f"<div class='mini-kpi'><div class='mini-kpi-label'>{T['expiry_lbl']}</div><div class='mini-kpi-val'>{T['days_unit'].format(n=s_exp)}</div></div>", unsafe_allow_html=True)

                if cls == "high":
                    st.markdown(f"<div class='alert-high'>{T['alert_high'].format(days=days_left, lead=s_lead, qty=reorder)}</div>", unsafe_allow_html=True)
                elif cls == "med":
                    st.markdown(f"<div class='alert-med'>{T['alert_med'].format(rop=s_rop, qty=reorder)}</div>", unsafe_allow_html=True)
                else:
                    st.markdown(f"<div class='alert-low'>{T['alert_low'].format(days=days_left, lead=s_lead)}</div>", unsafe_allow_html=True)

        # Alt Bölüm: Canlı Kaydırıcılar + 7 Günlük Çizgi Grafiği
        sl_col, ch_col = st.columns([4.2, 5.8], gap="medium")

        with sl_col:
            with st.container(border=True):
                st.markdown(T["sim_title"])
                st.caption(T["sim_sub"])
                st.slider(T["sl_stock"], min(0, current["stock"]), max(250, current["stock"]), current["stock"], key=f"stock_{c_sliders_key}")
                st.slider(T["sl_sales"], min(0, current["daily_sales"]), max(80, current["daily_sales"]), current["daily_sales"], key=f"sales_{c_sliders_key}")
                st.slider(T["sl_lead"], min(0, current["lead_time"]), max(14, current["lead_time"]), current["lead_time"], key=f"lead_{c_sliders_key}")
                st.slider(T["sl_rop"], min(0, current["rop"]), max(200, current["rop"]), current["rop"], key=f"rop_{c_sliders_key}")
                st.slider(T["sl_exp"], min(0, current["expiry"]), max(365, current["expiry"]), current["expiry"], key=f"exp_{c_sliders_key}")
                st.toggle(T["tg_promo"], value=current["promo"], key=f"promo_{c_sliders_key}")

        with ch_col:
            with st.container(border=True):
                st.markdown(T["chart_title"])
                st.caption(T["chart_sub"])
                days_labels = T["days_axis"]
                proj = [max(0, round(s_stock - eff_sales * d, 1)) for d in range(8)]

                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=days_labels, y=proj, mode="lines+markers", name=T["proj_name"],
                    line=dict(color="#0284c7", width=3),
                    marker=dict(size=8, color="#0284c7"),
                    fill="tozeroy", fillcolor="rgba(2, 132, 199, 0.12)",
                ))
                fig.add_trace(go.Scatter(
                    x=days_labels, y=[s_rop] * 8, mode="lines", name=T["rop_name"],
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

# ===================== SEKME 2: MODEL KARŞILAŞTIRMASI =====================
with tab2:
    cls_df = get_classification_df()
    reg_df = get_regression_df()
    cc = T["cls_cols"]

    with st.container(border=True):
        st.subheader(T["cls_title"])
        st.dataframe(cls_df, use_container_width=True, hide_index=True)
        melted = cls_df.melt(
            id_vars=cc["Model"],
            value_vars=[cc["Precision"], cc["Recall"], cc["F1"], cc["ROC"]],
            var_name=T["metric_var"],
            value_name=T["score_var"],
        )
        fig_c = px.bar(
            melted, x=cc["Model"], y=T["score_var"], color=T["metric_var"],
            barmode="group", range_y=[0.7, 1.01],
            color_discrete_sequence=["#0284c7", "#f59e0b", "#10b981", "#6366f1"],
        )
        fig_c.update_layout(plot_bgcolor="#ffffff", paper_bgcolor="#ffffff", height=320)
        st.plotly_chart(fig_c, use_container_width=True)

    with st.container(border=True):
        st.subheader(T["reg_title"])
        st.dataframe(reg_df, use_container_width=True, hide_index=True)

# ===================== SEKME 3: VERİ SETİ VE SIZINTI =====================
with tab3:
    st.warning(T["leak_warn"])
    fb_df = get_feature_before_df()
    fa_df = get_feature_after_df()
    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.subheader(T["before_title"])
            fb = px.bar(
                fb_df.sort_values(T["imp_col"]),
                x=T["imp_col"], y=T["feat_col"], orientation="h",
                color=T["type_col"],
                color_discrete_map={T["leak_type"]: "#ef4444", T["valid_type"]: "#64748b"},
            )
            fb.update_layout(plot_bgcolor="#ffffff", paper_bgcolor="#ffffff", height=320)
            st.plotly_chart(fb, use_container_width=True)
    with c2:
        with st.container(border=True):
            st.subheader(T["after_title"])
            fa = px.bar(
                fa_df.sort_values(T["imp_col"]),
                x=T["imp_col"], y=T["feat_col"], orientation="h",
                color_discrete_sequence=["#10b981"],
            )
            fa.update_layout(plot_bgcolor="#ffffff", paper_bgcolor="#ffffff", height=320)
            st.plotly_chart(fa, use_container_width=True)

# ===================== SEKME 4: SİSTEM GENEL BAKIŞ =====================
with tab4:
    with st.container(border=True):
        st.subheader(T["arch_title"])
        cols = st.columns(5)
        for col, (title, desc) in zip(cols, T["steps"]):
            col.markdown(
                f"<div class='mini-kpi' style='height:125px;'><strong>{title}</strong><br>"
                f"<span style='font-size:12px;color:#475569;'>{desc}</span></div>",
                unsafe_allow_html=True,
            )
