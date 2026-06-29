# ============================================================
#  FASE 5 — TROPICAL CATTLE EWS DASHBOARD
#  Geospatial-Stratified Multi-Model Classification
#  ============================================================
#  Fitur:
#  1. Research Analytics (Confusion Matrix + Feature Importance)
#  2. Single Query Predictor
#  3. Batch Query (CSV Upload)
#  4. Knowledge Rules (IF-THEN)
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import os
import plotly.graph_objects as go
import plotly.express as px

# ============================================
# 1. KONFIGURASI HALAMAN
# ============================================
st.set_page_config(
    page_title="Tropical Cattle EWS",
    page_icon="🐄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================
# 2. PALET WARNA (TEGAS, TIDAK KONTRASTIF BERLEBIHAN)
# ============================================
# Warna Kawasan (cukup untuk badge/chart)
REGION_COLORS = {
    "Tropical Africa": "#9CB080",      # Sage Green
    "Tropical Asia": "#618764",        # Muted Forest
    "Tropical Australia/Oceania": "#2B5748", # Deep Pine
    "Tropical South America": "#273338", # Slate/Charcoal
}
# Warna Model
MODEL_COLORS = {
    "Decision Tree": "#9CB080",
    "Naive Bayes": "#618764",
    "Random Forest": "#2B5748",
    "XGBoost": "#273338",
}
# Warna Domain
DOMAIN_COLORS = {
    "Klinis": "#DC2626",               # Tetap merah agar notifikasi klinis jelas
    "Ekologi": "#618764",              # Muted Forest
    "Genetika/Manajemen": "#2B5748",   # Deep Pine
}

# ============================================
# 3. CSS MINIMALIS (Hanya untuk memperbaiki tampilan dasar)
# ============================================
st.markdown("""
<style>
    /* 1. GLOBAL TEXT & BACKGROUND */
    .stApp {
        background-color: #F7F9F4; /* Putih dengan hint Sage (Sangat terang) agar UI bersih */
        font-family: 'Inter', 'Segoe UI', Roboto, sans-serif;
    }
    
    /* Memaksa semua teks menjadi warna Slate/Charcoal dari palet */
    .stApp, .stApp p, .stApp span, label, h1, h2, h3, h4, h5, h6 {
        color: #273338 !important; 
    }

    /* 2. SIDEBAR */
    [data-testid="stSidebar"] {
        background-color: #9CB080; /* Sage Green */
        border-right: 1px solid #618764;
        padding-top: 20px;
    }
    /* Khusus teks di sidebar, jika background gelap, pastikan teks tetap kontras */
    [data-testid="stSidebar"] * {
        color: #273338 !important;
    }

    /* 3. INPUT FORM & DROPDOWN */
    input, select, textarea, div[data-baseweb="select"] *, div[data-baseweb="input"] * {
        color: #273338 !important;
        -webkit-text-fill-color: #273338 !important;
    }
    div[data-baseweb="input"] > div, div[data-baseweb="select"] > div {
        border: 1px solid #618764 !important; /* Border Muted Forest */
        border-radius: 8px !important;
        background: #FFFFFF !important; 
        box-shadow: inset 0 1px 2px rgba(0,0,0,0.03);
    }

    /* 4. KARTU & METRIK (CARDS) */
    .custom-card, .metric-box, [data-testid="metric-container"] {
        background-color: #FFFFFF !important;
        border-radius: 12px;
        padding: 16px;
        box-shadow: 0 4px 10px rgba(39, 51, 56, 0.06); /* Shadow dengan tone Slate */
        border: 1px solid #9CB080;
        margin-bottom: 16px;
        transition: transform 0.2s ease;
    }
    .metric-box:hover, [data-testid="metric-container"]:hover {
        transform: translateY(-2px);
    }
    
    [data-testid="stMetricValue"] {
        color: #273338 !important;
        font-weight: 800 !important;
    }
    [data-testid="stMetricLabel"] {
        color: #618764 !important; /* Label Muted Forest */
        font-weight: 600 !important;
        font-size: 0.95rem !important;
    }

    /* 5. TOMBOL (BUTTONS) */
    .stButton > button, .stButton > button * {
        background-color: #2B5748 !important; /* Deep Pine */
        color: #FFFFFF !important; /* Teks putih agar terbaca jelas */
        border: none;
        border-radius: 8px;
        font-weight: 700;
        padding: 0.6rem 1.5rem;
        transition: all 0.3s ease-in-out;
    }
    .stButton > button:hover {
        background-color: #273338 !important; /* Berubah ke Slate saat di-hover */
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(39, 51, 56, 0.2);
    }

    /* 6. TABS NAVIGATION */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        border-bottom: 2px solid #9CB080;
    }
    .stTabs [data-baseweb="tab-list"] button {
        color: #618764 !important; 
        background-color: transparent;
        font-weight: 600;
        border-radius: 8px 8px 0 0;
        padding: 10px 24px;
        border-bottom: 3px solid transparent;
        transition: background-color 0.2s;
    }
    .stTabs [data-baseweb="tab-list"] button:hover {
        background-color: #F7F9F4;
    }
    .stTabs [data-baseweb="tab-list"] button[aria-selected="true"] {
        color: #273338 !important;
        border-bottom: 3px solid #2B5748; /* Garis bawah tab aktif Deep Pine */
        background-color: #FFFFFF;
    }

    /* 7. ALERTS (PENGECUALIAN UX UNTUK EWS) */
    /* Sakit = Merah (Krusial untuk EWS) */
    .alert-sakit, .alert-sakit * { color: #7F1D1D !important; }
    .alert-sakit {
        background-color: #FEF2F2;
        border-left: 6px solid #DC2626;
        padding: 16px 20px;
        border-radius: 8px;
    }
    /* Sehat = Menggunakan palet Sage */
    .alert-sehat, .alert-sehat * { color: #2B5748 !important; }
    .alert-sehat {
        background-color: #9CB080; /* Sage muda */
        border-left: 6px solid #2B5748;
        padding: 16px 20px;
        border-radius: 8px;
    }

    /* 8. HEADERS & DIVIDERS */
    .main-header {
        font-size: 2.4rem;
        font-weight: 900;
        color: #273338;
        margin-bottom: 4px;
        letter-spacing: -0.02em;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #618764;
        margin-bottom: 24px;
        font-weight: 500;
    }
    hr {
        margin: 1.5rem 0;
        border: 0;
        border-top: 1px solid #9CB080; 
    }
    
    /* Expander */
    .streamlit-expanderHeader {
        font-weight: 600;
        color: #273338 !important;
        background-color: #F7F9F4;
        border-radius: 6px;
    }
</style>
""", unsafe_allow_html=True)

# ============================================
# 4. LOAD ENGINE (MODELS & METADATA)
# ============================================
MODEL_DIR = "ews_models"

@st.cache_resource
def load_metadata():
    with open(f"{MODEL_DIR}/metadata.json", "r") as f:
        return json.load(f)

@st.cache_resource
def load_rules():
    with open(f"{MODEL_DIR}/rules.json", "r") as f:
        return json.load(f)

@st.cache_resource
def load_pipeline(region):
    safe = region.replace(" ", "_").replace("/", "_")
    return joblib.load(f"{MODEL_DIR}/pipeline_{safe}.joblib")

@st.cache_resource
def load_model(region, model_name):
    safe_r = region.replace(" ", "_").replace("/", "_")
    safe_m = model_name.replace(" ", "_")
    return joblib.load(f"{MODEL_DIR}/model_{safe_r}_{safe_m}.joblib")

if not os.path.exists(f"{MODEL_DIR}/metadata.json"):
    st.error("🚨 Folder `ews_models/` tidak ditemukan. Ekstrak hasil export dari Colab terlebih dahulu.")
    st.stop()

meta = load_metadata()
rules = load_rules()
REGIONS = meta["REGION_LIST"]
NUM_FEATS = meta["NUMERICAL_FEATURES"]
CAT_FEATS = meta["CATEGORICAL_FEATURES"]
MODELS = meta["MODEL_NAMES"]
df_bench = pd.DataFrame(meta["benchmark"])

# ============================================
# 5. SIDEBAR
# ============================================
with st.sidebar:
    st.markdown("### ⚠️ KUAT. EWS")
    st.caption("Livestock Early Warning System")
    st.divider()
    
    selected_region = st.selectbox(
        "Kawasan Tropis",
        REGIONS,
        format_func=lambda x: x.replace("Tropical ", "")
    )
    selected_model = st.selectbox(
        "Model Klasifikasi",
        MODELS,
        index=2  # Random Forest default
    )
    
    st.divider()
    st.markdown("**Performa Model Terpilih**")
    row = df_bench[
        (df_bench["Region_Full"] == selected_region) &
        (df_bench["Model"] == selected_model)
    ]
    if not row.empty:
        r = row.iloc[0]
        col1, col2 = st.columns(2)
        col1.metric("F1-Score", f"{r['F1-Score']:.1f}%")
        col2.metric("AUC-ROC", f"{r['AUC-ROC']:.1f}%")
        st.metric("Akurasi", f"{r['Accuracy']:.1f}%")
    st.divider()
    st.caption("Geospatial-Stratified Multi-Model · KDD Pipeline")

# ============================================
# 6. HEADER UTAMA
# ============================================
st.markdown('<div class="main-header">⚠️ Tropical Cattle EWS</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Geospatial-Stratified Classification · 4 Sub-Regions · Explainable AI</div>', unsafe_allow_html=True)

# ============================================
# 7. TABS
# ============================================
tab1, tab2, tab3, tab4 = st.tabs([
    "📈Research Analytics",
    "🔍 Single Query",
    "📁 Batch Query",
    "📋 Knowledge Rules"
])

# ============================================================
# TAB 1: RESEARCH ANALYTICS
# ============================================================
with tab1:
    # Metric Utama
    col_m1, col_m2, col_m3, col_m4 = st.columns(4)
    col_m1.metric("🟡 Best F1-Score", f"{df_bench['F1-Score'].max():.1f}%")
    col_m2.metric("🔵 Best AUC-ROC", f"{df_bench['AUC-ROC'].max():.1f}%")
    col_m3.metric("🟢 Best Accuracy", f"{df_bench['Accuracy'].max():.1f}%")
    col_m4.metric("🔴 Avg F1 (16 Models)", f"{df_bench['F1-Score'].mean():.1f}%")
    
    st.divider()
    
    # Confusion Matrix Section
    st.subheader("🔴 Confusion Matrix (Data Uji)")
    
    col_cm1, col_cm2 = st.columns([1, 2])
    with col_cm1:
        cm_region = st.selectbox("Kawasan", REGIONS, format_func=lambda x: x.replace("Tropical", "").strip(), key="cm_reg")
        cm_model = st.selectbox("Model", MODELS, index=2, key="cm_mod")
    
    cm_data = df_bench[(df_bench["Region_Full"] == cm_region) & (df_bench["Model"] == cm_model)]
    
    with col_cm2:
        if not cm_data.empty:
            r = cm_data.iloc[0]
            tn, fp, fn, tp = int(r["TN"]), int(r["FP"]), int(r["FN"]), int(r["TP"])
            cm_mat = np.array([[tn, fp], [fn, tp]])
            
            fig = go.Figure(data=go.Heatmap(
                z=cm_mat,
                x=["Pred: Sehat", "Pred: Sakit"],
                y=["Aktual: Sehat", "Aktual: Sakit"],
                text=cm_mat,
                texttemplate="%{text}",
                textfont={"size": 18, "color": "#FFFFFF"},
                colorscale="Blues",
                showscale=False,
                xgap=4, ygap=4
            ))
            fig.update_layout(
                height=280,
                margin=dict(l=20, r=20, t=20, b=20),
                font=dict(color="#1A202C", size=13),
                xaxis=dict(side="bottom")
            )
            st.plotly_chart(fig, use_container_width=True)
            
            # Detail metrics
            a, b, c, d = st.columns(4)
            a.metric("Recall (Sensitivity)", f"{r['Recall']:.1f}%")
            b.metric("Specificity", f"{r['Specificity']:.1f}%")
            c.metric("Precision", f"{r['Precision']:.1f}%")
            d.metric("F1-Score", f"{r['F1-Score']:.1f}%")
    
    st.divider()
    
    # Feature Importance & Heatmaps
    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("🟢 Feature Importance (RF)")
        sel_fi = st.selectbox("Pilih Kawasan", REGIONS, format_func=lambda x: x.replace("Tropical", "").strip(), key="fi")
        imp_df = pd.DataFrame(meta["importance"][sel_fi]).head(10)
        imp_df["color"] = imp_df["Domain"].map(DOMAIN_COLORS)
        
        fig = go.Figure(go.Bar(
            x=imp_df["Importance_pct"],
            y=imp_df["Feature"],
            orientation="h",
            marker_color=imp_df["color"],
            text=imp_df["Importance_pct"].round(1).astype(str) + "%",
            textposition="outside"
        ))
        fig.update_layout(
            height=350,
            margin=dict(l=0, r=40, t=10, b=0),
            xaxis_title="Importance (%)",
            yaxis=dict(autorange="reversed"),
            font=dict(color="#1A202C")
        )
        st.plotly_chart(fig, use_container_width=True)
        
    with col_right:
        st.subheader("📈 Heatmap Performa (F1)")
        pivot = df_bench.pivot_table(index="Model", columns="Kawasan", values="F1-Score")
        fig = go.Figure(go.Heatmap(
            z=pivot.values,
            x=pivot.columns,
            y=pivot.index,
            text=pivot.values.round(1),
            texttemplate="%{text}%",
            colorscale="YlOrRd",
            zmin=58, zmax=70,
            showscale=True
        ))
        fig.update_layout(height=350, margin=dict(l=0, r=0, t=10, b=0), font=dict(color="#1A202C"))
        st.plotly_chart(fig, use_container_width=True)
    
    st.divider()
    st.subheader("🟠 Tabel Benchmark Lengkap")
    st.dataframe(
        df_bench[["Kawasan", "Model", "Accuracy", "Precision", "Recall", "F1-Score", "AUC-ROC", "Specificity"]]
        .sort_values(["Kawasan", "F1-Score"], ascending=[True, False])
        .style.format({
            "Accuracy": "{:.2f}%", "Precision": "{:.2f}%", "Recall": "{:.2f}%",
            "F1-Score": "{:.2f}%", "AUC-ROC": "{:.2f}%", "Specificity": "{:.2f}%"
        }).highlight_max(subset=["F1-Score", "AUC-ROC"], color="#E8F5E9"),
        use_container_width=True, height=400
    )

# ============================================================
# TAB 2: SINGLE QUERY
# ============================================================
with tab2:
    st.subheader(f"🔍 Prediksi Individu — {selected_region.replace('Tropical', '').strip()}")
    st.caption(f"Menggunakan model: **{selected_model}**")
    
    with st.form("single_form"):
        # 2 kolom untuk input
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Data Klinis**")
            milk = st.number_input("Milk Yield (L/hari)", 0.0, 40.0, 8.5, 0.1)
            prev = st.number_input("Prev Week Yield (L)", 0.0, 40.0, 9.2, 0.1)
            temp = st.number_input("Suhu Tubuh (°C)", 36.0, 42.0, 38.5, 0.1)
            hr = st.number_input("Detak Jantung (bpm)", 30, 120, 72)
            resp = st.number_input("Respiratory Rate", 10, 80, 28)
            rum = st.number_input("Ruminasi (jam/hari)", 0.0, 14.0, 7.5, 0.1)
            
        with col2:
            st.markdown("**Data Ekologi & Manajemen**")
            bcs = st.number_input("Body Condition Score", 1.0, 5.0, 3.2, 0.1)
            resting = st.number_input("Resting Hours", 0.0, 24.0, 10.0, 0.5)
            feed = st.number_input("Feed Quantity (kg)", 0.0, 40.0, 12.0, 0.5)
            water = st.number_input("Water Intake (L)", 0.0, 120.0, 45.0, 1.0)
            amb = st.number_input("Suhu Ambient (°C)", 10.0, 50.0, 28.0, 0.5)
            parity = st.number_input("Parity", 1, 10, 2)
            breed = st.selectbox("Breed", ["Holstein-Friesian", "Brahman", "Jersey", "NDama", "Other"])
            mgmt = st.selectbox("Management System", ["Intensive", "Semi-Intensive", "Extensive"])
        
        submitted = st.form_submit_button("🔍 Prediksi Sekarang", use_container_width=True)
    
    if submitted:
        input_dict = {
            "Body_Temperature_C": temp, "Heart_Rate_bpm": hr, "Respiratory_Rate": resp,
            "Rumination_Time_hrs": rum, "Resting_Hours": resting, "Body_Condition_Score": bcs,
            "Milk_Yield_L": milk, "Previous_Week_Avg_Yield": prev,
            "Feed_Quantity_kg": feed, "Water_Intake_L": water, "Ambient_Temperature_C": amb,
            "Parity": float(parity), "Breed": breed, "Management_System": mgmt
        }
        df_in = pd.DataFrame([input_dict])
        
        try:
            pipe = load_pipeline(selected_region)
            model = load_model(selected_region, selected_model)
            X = pipe.transform(df_in)
            if selected_model == "Naive Bayes":
                X = X[:, :len(NUM_FEATS)]
            
            pred = model.predict(X)[0]
            proba = model.predict_proba(X)[0]
            prob_sakit = proba[1] * 100
            
            st.divider()
            col_r1, col_r2 = st.columns([1, 1])
            with col_r1:
                if pred == 1:
                    st.markdown(f"""
                    <div class="alert-sakit">
                        <h3 style="margin:0; color:#C53030;">⚠️ Status: SAKIT</h3>
                        <p style="margin:4px 0; font-weight:600;">Probabilitas Infeksi: {prob_sakit:.1f}%</p>
                        <p style="margin:0; font-size:0.9rem;">Disarankan: Isolasi dan pemeriksaan dokter hewan.</p>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class="alert-sehat">
                        <h3 style="margin:0; color:#276749;">✅ Status: SEHAT</h3>
                        <p style="margin:4px 0; font-weight:600;">Probabilitas Infeksi: {prob_sakit:.1f}%</p>
                        <p style="margin:0; font-size:0.9rem;">Kondisi normal, lanjutkan monitoring rutin.</p>
                    </div>
                    """, unsafe_allow_html=True)
                    
                # Gauge
                fig = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=round(prob_sakit, 1),
                    title={"text": "Risk Score"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": "#E53E3E" if prob_sakit > 50 else "#38A169"},
                        "steps": [
                            {"range": [0, 30], "color": "#F0FFF4"},
                            {"range": [30, 60], "color": "#FFFFF0"},
                            {"range": [60, 100], "color": "#FFF5F5"}
                        ],
                        "threshold": {"line": {"color": "#E53E3E", "width": 4}, "value": 50}
                    },
                    number={"suffix": "%"}
                ))
                fig.update_layout(height=200, margin=dict(l=20, r=20, t=40, b=20))
                st.plotly_chart(fig, use_container_width=True)
                
            with col_r2:
                st.markdown("**💡 Rekomendasi Operasional**")
                # Simple rule-based recommendation based on z-score (manual approximation)
                recs = []
                if milk < 6.0: recs.append("🔴 Produksi susu rendah -> periksa mastitis.")
                if temp > 39.0: recs.append("🔴 Demam -> indikasi infeksi sistemik.")
                if rum < 5.0: recs.append("🟡 Ruminasi rendah -> gangguan metabolik.")
                if not recs: recs = ["✅ Semua parameter dalam batas normal."]
                for r in recs:
                    st.markdown(f"- {r}")
        except Exception as e:
            st.error(f"Terjadi error: {e}")

# ============================================================
# TAB 3: BATCH QUERY
# ============================================================
with tab3:
    st.subheader("📁 Batch Prediction (Massal)")
    
    with st.expander("📋 Format CSV"):
        st.markdown("""
        File harus memiliki kolom: `Body_Temperature_C`, `Heart_Rate_bpm`, `Respiratory_Rate`, `Rumination_Time_hrs`, 
        `Resting_Hours`, `Body_Condition_Score`, `Milk_Yield_L`, `Previous_Week_Avg_Yield`, 
        `Feed_Quantity_kg`, `Water_Intake_L`, `Ambient_Temperature_C`, `Parity`, `Breed`, `Management_System`.
        """)
        sample = pd.DataFrame([{
            "Body_Temperature_C": 38.5, "Heart_Rate_bpm": 72, "Respiratory_Rate": 28,
            "Rumination_Time_hrs": 7.5, "Resting_Hours": 10.0, "Body_Condition_Score": 3.2,
            "Milk_Yield_L": 8.5, "Previous_Week_Avg_Yield": 9.2,
            "Feed_Quantity_kg": 12.0, "Water_Intake_L": 45.0, "Ambient_Temperature_C": 28.0,
            "Parity": 2, "Breed": "Holstein-Friesian", "Management_System": "Intensive"
        }])
        st.download_button("⬇️ Download Template", sample.to_csv(index=False), "template.csv", "text/csv")
    
    col_b1, col_b2 = st.columns([1, 3])
    with col_b1:
        batch_region = st.selectbox("Kawasan", REGIONS, format_func=lambda x: x.replace("Tropical", "").strip(), key="b_reg")
        batch_model = st.selectbox("Model", MODELS, index=2, key="b_mod")
    
    with col_b2:
        uploaded = st.file_uploader("Upload CSV", type=["csv"])
    
    if uploaded:
        df = pd.read_csv(uploaded)
        st.success(f"✅ {len(df)} baris dimuat.")
        
        if st.button("🚀 Jalankan Prediksi Massal"):
            try:
                pipe = load_pipeline(batch_region)
                model = load_model(batch_region, batch_model)
                X = pipe.transform(df[NUM_FEATS + CAT_FEATS])
                if batch_model == "Naive Bayes":
                    X = X[:, :len(NUM_FEATS)]
                
                preds = model.predict(X)
                probas = model.predict_proba(X)[:, 1] * 100
                
                df["Prediksi"] = ["SAKIT" if p == 1 else "SEHAT" for p in preds]
                df["Risk_Score"] = probas.round(2)
                df["Risk_Level"] = pd.cut(probas, bins=[0, 30, 50, 70, 100], labels=["Rendah", "Sedang", "Tinggi", "Kritis"])
                
                st.divider()
                c1, c2, c3 = st.columns(3)
                c1.metric("Total Sapi", len(df))
                c2.metric("Terdeteksi SAKIT", sum(preds), delta=f"{sum(preds)/len(df)*100:.1f}%")
                c3.metric("Rata-rata Risk Score", f"{probas.mean():.1f}%")
                
                st.dataframe(df[["Milk_Yield_L", "Body_Temperature_C", "Prediksi", "Risk_Score", "Risk_Level"]].head(20), use_container_width=True)
                # Cek apakah ada kolom "Actual_Status" di file yang diupload
                if "Actual_Status" in df.columns:
                    y_true = df["Actual_Status"].astype(int)
                    y_pred = preds  # preds adalah array hasil prediksi (0/1)

                    from sklearn.metrics import confusion_matrix, accuracy_score, recall_score, precision_score, f1_score

                    # Hitung confusion matrix dengan urutan [1, 0] agar kita bisa ambil TP, FP, FN, TN
                    cm = confusion_matrix(y_true, y_pred, labels=[1, 0])
                    tp, fp, fn, tn = cm.ravel()

                    # Matriks yang akan ditampilkan: [[TN, FP], [FN, TP]]
                    cm_display = np.array([[tn, fp], [fn, tp]])

                    # Metrik
                    acc = accuracy_score(y_true, y_pred)
                    rec = recall_score(y_true, y_pred, zero_division=0)
                    prec = precision_score(y_true, y_pred, zero_division=0)
                    f1 = f1_score(y_true, y_pred, zero_division=0)
                    spec = tn / (tn + fp) if (tn + fp) > 0 else 0

                    st.divider()
                    st.subheader("📊 Confusion Matrix & Evaluasi Model")

                    col_cm, col_metrik = st.columns([1, 1])
                    with col_cm:
                        fig_cm = go.Figure(data=go.Heatmap(
                            z=cm_display,
                            x=["Pred: Sehat", "Pred: Sakit"],
                            y=["Aktual: Sehat", "Aktual: Sakit"],
                            text=cm_display,
                            texttemplate="%{text}",
                            textfont={"size": 18, "color": "#FFFFFF"},
                            colorscale="Blues",
                            showscale=False,
                            xgap=4, ygap=4
                        ))
                        fig_cm.update_layout(
                            height=280,
                            margin=dict(l=20, r=20, t=20, b=20),
                            font=dict(color="#1A202C", size=13),
                            xaxis=dict(side="bottom")
                        )
                        st.plotly_chart(fig_cm, use_container_width=True)

                    with col_metrik:
                        st.markdown("**Metrik Evaluasi**")
                        met1, met2 = st.columns(2)
                        met1.metric("Recall (Sensitivity)", f"{rec*100:.1f}%")
                        met2.metric("Specificity", f"{spec*100:.1f}%")
                        met3, met4 = st.columns(2)
                        met3.metric("Precision", f"{prec*100:.1f}%")
                        met4.metric("F1-Score", f"{f1*100:.1f}%")
                        st.info("💡 **Interpretasi:** Recall tinggi berarti sistem mampu menangkap sebagian besar kasus sakit (false negative rendah).")

                    with st.expander("📋 Detail Nilai CM"):
                        st.write(f"**True Negative (TN):** {tn}  →  Model memprediksi SEHAT, benar SEHAT")
                        st.write(f"**False Positive (FP):** {fp}  →  Model memprediksi SAKIT, padahal SEHAT")
                        st.write(f"**False Negative (FN):** {fn}  →  Model memprediksi SEHAT, padahal SAKIT")
                        st.write(f"**True Positive (TP):** {tp}  →  Model memprediksi SAKIT, benar SAKIT")
                        total = tn + fp + fn + tp
                        st.write(f"**Total sampel uji:** {total:,} ekor")
                else:
                    st.warning("⚠️ **Confusion Matrix Tidak Dapat Ditampilkan:** File CSV yang Anda unggah tidak memiliki kolom **`Actual_Status`** (Kunci Jawaban). Silakan tambahkan kolom tersebut berisi angka 1 (Sakit) atau 0 (Sehat) untuk mengaktifkan fitur Evaluasi Model ini.")

                st.download_button("⬇️ Download Hasil", df.to_csv(index=False), "hasil_prediksi.csv", "text/csv")
            except Exception as e:
                st.error(f"Error: {e}")

# ============================================================
# TAB 4: KNOWLEDGE RULES
# ============================================================
with tab4:
    st.subheader("📋 IF-THEN Knowledge Rules")
    
    sel_rules = st.selectbox("Pilih Kawasan", REGIONS, format_func=lambda x: x.replace("Tropical", "").strip())
    rules_data = rules.get(sel_rules, {"sakit": [], "sehat": []})
    
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f"**⚠️ Rules SAKIT ({len(rules_data['sakit'])})**")
        for i, rule in enumerate(rules_data["sakit"][:8], 1):
            with st.expander(f"Rule S{i} | Conf: {rule['confidence']}% | Support: {rule['support']}"):
                for cond in rule["conditions"]:
                    st.code(cond, language="text")
                st.markdown(f"→ **Prediksi: SAKIT** ({rule['n_sakit']} sakit / {rule['n_sehat']} sehat)")
                st.progress(rule["confidence"]/100)
    
    with col2:
        st.markdown(f"**✅ Rules SEHAT ({len(rules_data['sehat'])})**")
        for i, rule in enumerate(rules_data["sehat"][:8], 1):
            with st.expander(f"Rule H{i} | Conf: {rule['confidence']}% | Support: {rule['support']}"):
                for cond in rule["conditions"]:
                    st.code(cond, language="text")
                st.markdown(f"→ **Prediksi: SEHAT** ({rule['n_sehat']} sehat / {rule['n_sakit']} sakit)")
                st.progress(rule["confidence"]/100)