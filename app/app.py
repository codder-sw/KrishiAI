import os
import sys
import io
from datetime import datetime

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from predict import recommend, _market_df, FEATURES

# ----------------------------------------------------------------------------
# PAGE CONFIG
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="KrishiAI - Smart Crop Recommendation",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------------------------------------------------------
# TRANSLATIONS
# ----------------------------------------------------------------------------
T = {
    "en": {
        "app_title": "KrishiAI — Smart Crop Recommendation",
        "app_caption": "AI-powered crop advisor with explainable predictions and profit estimates.",
        "nav_predict": "🌾 Predict",
        "nav_compare": "📊 Compare Crops",
        "nav_dashboard": "📈 Dashboard",
        "nav_history": "📜 History",
        "nav_about": "ℹ️ About",
        "language": "Language",
        "farm_inputs": "Farm Inputs",
        "presets": "Quick Presets",
        "preset_placeholder": "Choose a preset...",
        "nitrogen": "Nitrogen (N)",
        "phosphorus": "Phosphorus (P)",
        "potassium": "Potassium (K)",
        "temperature": "Temperature (°C)",
        "humidity": "Humidity (%)",
        "ph": "Soil pH",
        "rainfall": "Rainfall (mm)",
        "recommend_btn": "🌱 Recommend Crops",
        "calculating": "Analyzing your soil & climate data...",
        "top_crops": "Top 3 Recommended Crops",
        "confidence": "Confidence",
        "est_profit": "Est. profit/ha",
        "why_crop": "Why this crop? (Explainability)",
        "increases": "increases the likelihood of this crop",
        "decreases": "decreases the likelihood of this crop",
        "no_shap": "Explanation not available for this crop.",
        "profit_compare": "Profit Comparison",
        "profit_ylabel": "Estimated Profit per Hectare (INR)",
        "empty_state": "Enter your soil & climate values in the sidebar, then click 'Recommend Crops'.",
        "input_snapshot": "Your Input Snapshot",
        "download_csv": "⬇️ Download Report (CSV)",
        "compare_title": "Compare All Crops by Profitability",
        "compare_caption": "Ranked by estimated profit per hectare, based on average market data.",
        "sort_by": "Sort by",
        "top_n": "Show top N crops",
        "dash_title": "Market Overview Dashboard",
        "dash_caption": "Key stats across all crops tracked in the system.",
        "dash_most_profit": "Most Profitable Crop",
        "dash_highest_yield": "Highest Yield Crop",
        "dash_cheapest": "Lowest Cost to Grow",
        "dash_avg_profit": "Average Profit/ha (all crops)",
        "dash_top10": "Top 10 Crops by Profit",
        "dash_cost_vs_profit": "Cost vs Profit — All Crops",
        "hist_title": "Your Prediction History",
        "hist_caption": "Recommendations you've generated in this session.",
        "hist_empty": "No predictions yet. Go to the Predict page and try one!",
        "hist_clear": "🗑️ Clear History",
        "about_title": "About KrishiAI",
        "about_body": """
KrishiAI helps farmers choose the most suitable and profitable crop
based on their soil nutrients (N, P, K), local climate conditions,
and current market economics.

**How it works:**
1. You enter soil nutrient values and climate conditions (or pick a quick preset).
2. A trained machine learning model predicts the top-3 best-suited crops.
3. SHAP explainability shows exactly *why* each crop was recommended.
4. Market data estimates expected profit per hectare for each crop.
5. Every prediction is saved to your session History for later comparison.

**Tech stack:** Python, scikit-learn, SHAP, Streamlit, Plotly.

Built to make crop selection data-driven, transparent, and farmer-friendly.
        """,
        "driver": "Factor",
        "impact": "Impact",
        "timestamp": "Time",
    },
    "hi": {
        "app_title": "कृषिAI — स्मार्ट फसल सिफारिश",
        "app_caption": "AI आधारित फसल सलाहकार — समझने योग्य भविष्यवाणी और मुनाफे के अनुमान के साथ।",
        "nav_predict": "🌾 सिफारिश",
        "nav_compare": "📊 फसल तुलना",
        "nav_dashboard": "📈 डैशबोर्ड",
        "nav_history": "📜 इतिहास",
        "nav_about": "ℹ️ जानकारी",
        "language": "भाषा",
        "farm_inputs": "खेत की जानकारी",
        "presets": "त्वरित प्रीसेट",
        "preset_placeholder": "एक प्रीसेट चुनें...",
        "nitrogen": "नाइट्रोजन (N)",
        "phosphorus": "फॉस्फोरस (P)",
        "potassium": "पोटैशियम (K)",
        "temperature": "तापमान (°C)",
        "humidity": "आर्द्रता (%)",
        "ph": "मिट्टी का pH",
        "rainfall": "वर्षा (mm)",
        "recommend_btn": "🌱 फसल सुझाव पाएं",
        "calculating": "आपकी मिट्टी और मौसम का विश्लेषण हो रहा है...",
        "top_crops": "शीर्ष 3 सुझाई गई फसलें",
        "confidence": "विश्वास स्तर",
        "est_profit": "अनुमानित मुनाफा/हेक्टेयर",
        "why_crop": "यह फसल क्यों? (कारण)",
        "increases": "इस फसल की संभावना को बढ़ा रहा है",
        "decreases": "इस फसल की संभावना को घटा रहा है",
        "no_shap": "इस फसल के लिए व्याख्या उपलब्ध नहीं है।",
        "profit_compare": "मुनाफे की तुलना",
        "profit_ylabel": "अनुमानित मुनाफा प्रति हेक्टेयर (INR)",
        "empty_state": "साइडबार में मिट्टी और मौसम की जानकारी भरें, फिर 'फसल सुझाव पाएं' दबाएं।",
        "input_snapshot": "आपकी दी गई जानकारी",
        "download_csv": "⬇️ रिपोर्ट डाउनलोड करें (CSV)",
        "compare_title": "सभी फसलों की मुनाफे के आधार पर तुलना",
        "compare_caption": "औसत बाजार आंकड़ों के आधार पर, अनुमानित मुनाफे प्रति हेक्टेयर के अनुसार क्रमबद्ध।",
        "sort_by": "क्रमबद्ध करें",
        "top_n": "कितनी फसलें दिखाएं",
        "dash_title": "बाजार अवलोकन डैशबोर्ड",
        "dash_caption": "सिस्टम में मौजूद सभी फसलों के मुख्य आंकड़े।",
        "dash_most_profit": "सबसे लाभदायक फसल",
        "dash_highest_yield": "सर्वाधिक उपज वाली फसल",
        "dash_cheapest": "सबसे कम लागत वाली फसल",
        "dash_avg_profit": "औसत मुनाफा/हेक्टेयर (सभी फसलें)",
        "dash_top10": "शीर्ष 10 फसलें (मुनाफे अनुसार)",
        "dash_cost_vs_profit": "लागत बनाम मुनाफा — सभी फसलें",
        "hist_title": "आपकी सिफारिश इतिहास",
        "hist_caption": "इस सत्र में आपके द्वारा बनाई गई सिफारिशें।",
        "hist_empty": "अभी तक कोई सिफारिश नहीं। 'सिफारिश' पेज पर जाकर एक आज़माएं!",
        "hist_clear": "🗑️ इतिहास साफ़ करें",
        "about_title": "कृषिAI के बारे में",
        "about_body": """
कृषिAI किसानों को उनकी मिट्टी के पोषक तत्वों (N, P, K), स्थानीय मौसम की
स्थिति, और मौजूदा बाजार भाव के आधार पर सबसे उपयुक्त और लाभदायक फसल
चुनने में मदद करता है।

**यह कैसे काम करता है:**
1. आप मिट्टी के पोषक तत्व और मौसम की जानकारी भरते हैं (या त्वरित प्रीसेट चुनें)।
2. एक प्रशिक्षित मशीन लर्निंग मॉडल शीर्ष 3 सबसे उपयुक्त फसलों की भविष्यवाणी करता है।
3. SHAP व्याख्या यह दिखाती है कि हर फसल की सिफारिश *क्यों* की गई।
4. बाजार डेटा हर फसल के लिए अनुमानित मुनाफा प्रति हेक्टेयर दिखाता है।
5. हर सिफारिश आपके सत्र इतिहास में सुरक्षित रहती है, बाद में तुलना के लिए।

**तकनीक:** Python, scikit-learn, SHAP, Streamlit, Plotly।

किसानों के लिए फसल चुनाव को डेटा-आधारित, पारदर्शी और आसान बनाने के लिए बनाया गया।
        """,
        "driver": "कारक",
        "impact": "प्रभाव",
        "timestamp": "समय",
    },
}

# ----------------------------------------------------------------------------
# QUICK PRESETS (typical soil/climate profiles)
# ----------------------------------------------------------------------------
PRESETS = {
    "🌧️ Rice belt (high rain, humid)": dict(N=90, P=42, K=43, temperature=25.0, humidity=82.0, ph=6.2, rainfall=230.0),
    "🌾 Wheat belt (dry, cool)":        dict(N=70, P=50, K=35, temperature=18.0, humidity=55.0, ph=6.8, rainfall=70.0),
    "🌱 Cotton region (hot, dry)":      dict(N=100, P=45, K=45, temperature=30.0, humidity=45.0, ph=7.2, rainfall=60.0),
    "🍇 Fruit orchard (moderate)":      dict(N=60, P=60, K=50, temperature=24.0, humidity=60.0, ph=6.5, rainfall=100.0),
    "🫘 Pulses/legumes (low input)":    dict(N=20, P=60, K=20, temperature=26.0, humidity=50.0, ph=7.0, rainfall=80.0),
}

# ----------------------------------------------------------------------------
# SESSION STATE DEFAULTS
# ----------------------------------------------------------------------------
if "lang" not in st.session_state:
    st.session_state.lang = "en"
if "page" not in st.session_state:
    st.session_state.page = "predict"
if "history" not in st.session_state:
    st.session_state.history = []
for k, v in dict(N=90, P=42, K=43, temperature=25.0, humidity=80.0, ph=6.5, rainfall=200.0).items():
    if k not in st.session_state:
        st.session_state[k] = v

lang = st.session_state.lang
t = T[lang]

# ----------------------------------------------------------------------------
# CUSTOM CSS — GREEN MODERN THEME
# ----------------------------------------------------------------------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;600;700&display=swap');

    html, body, [class*="css"] { font-family: 'Poppins', sans-serif; }

    .stApp {
        background: linear-gradient(160deg, #0b1f14 0%, #10301f 45%, #0b1f14 100%);
        color: #eaf5ec;
    }

    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f2818 0%, #123320 100%);
        border-right: 1px solid #1f4d30;
    }

    h1, h2, h3 { color: #d9f7e3 !important; }

    .krishi-card {
        background: rgba(255,255,255,0.04);
        border: 1px solid rgba(76, 209, 130, 0.25);
        border-radius: 16px;
        padding: 20px;
        box-shadow: 0 4px 18px rgba(0,0,0,0.35);
        margin-bottom: 10px;
    }

    .krishi-badge {
        display: inline-block;
        background: linear-gradient(135deg, #2ecc71, #27ae60);
        color: white;
        padding: 4px 14px;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        margin-bottom: 8px;
    }

    .kpi-card {
        background: rgba(255,255,255,0.04);
        border: 1px solid rgba(76, 209, 130, 0.25);
        border-radius: 16px;
        padding: 18px;
        text-align: center;
        box-shadow: 0 4px 18px rgba(0,0,0,0.3);
    }
    .kpi-label { font-size: 0.8rem; color: #a9d9b8; text-transform: uppercase; letter-spacing: 0.5px; }
    .kpi-value { font-size: 1.5rem; font-weight: 700; color: #eafff0; margin-top: 4px; }

    .stButton>button {
        background: linear-gradient(135deg, #2ecc71, #1e8449);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.6rem 1.2rem;
        font-weight: 600;
        transition: 0.2s ease-in-out;
        width: 100%;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 16px rgba(46, 204, 113, 0.35);
    }

    div[data-baseweb="tab-list"] { gap: 6px; }
    button[data-baseweb="tab"] {
        background: rgba(255,255,255,0.04);
        border-radius: 10px 10px 0 0;
        color: #cfe9d8;
    }

    .stAlert { border-radius: 12px; }
    hr { border-color: rgba(255,255,255,0.08); }
</style>
""", unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# SIDEBAR — NAVIGATION + LANGUAGE + PRESETS + INPUTS
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🌾 KrishiAI")

    lang_choice = st.radio(
        t["language"], options=["en", "hi"],
        format_func=lambda x: "English" if x == "en" else "हिन्दी",
        horizontal=True,
        index=0 if lang == "en" else 1,
    )
    if lang_choice != st.session_state.lang:
        st.session_state.lang = lang_choice
        st.rerun()

    st.markdown("---")

    page_labels = {
        "predict": t["nav_predict"], "compare": t["nav_compare"],
        "dashboard": t["nav_dashboard"], "history": t["nav_history"], "about": t["nav_about"],
    }
    page_choice = st.radio("Navigation", options=list(page_labels.keys()),
                            format_func=lambda k: page_labels[k], label_visibility="collapsed")
    st.session_state.page = page_choice

    st.markdown("---")
    st.markdown(f"**{t['farm_inputs']}**")

    preset_choice = st.selectbox(t["presets"], options=[t["preset_placeholder"]] + list(PRESETS.keys()))
    if preset_choice != t["preset_placeholder"]:
        for k, v in PRESETS[preset_choice].items():
            st.session_state[k] = v

    N = st.number_input(t["nitrogen"], 0, 200, key="N")
    P = st.number_input(t["phosphorus"], 0, 200, key="P")
    K = st.number_input(t["potassium"], 0, 200, key="K")
    temperature = st.slider(t["temperature"], 0.0, 50.0, key="temperature")
    humidity = st.slider(t["humidity"], 0.0, 100.0, key="humidity")
    ph = st.slider(t["ph"], 0.0, 14.0, key="ph")
    rainfall = st.slider(t["rainfall"], 0.0, 400.0, key="rainfall")
    submit = st.button(t["recommend_btn"], type="primary")

# ----------------------------------------------------------------------------
# HEADER
# ----------------------------------------------------------------------------
st.title(f"🌾 {t['app_title']}")
st.caption(t["app_caption"])
st.markdown("<hr>", unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# PAGE: PREDICT
# ----------------------------------------------------------------------------
if st.session_state.page == "predict":
    if submit:
        with st.spinner(t["calculating"]):
            results = recommend(N, P, K, temperature, humidity, ph, rainfall)

        st.session_state.history.append({
            "time": datetime.now().strftime("%H:%M:%S"),
            "N": N, "P": P, "K": K, "temperature": temperature,
            "humidity": humidity, "ph": ph, "rainfall": rainfall,
            "top_crop": results[0]["crop"].title(),
            "confidence": results[0]["confidence"],
            "profit": results[0]["profit"]["profit_per_ha_inr"] if results[0]["profit"] else None,
        })

        st.subheader(t["top_crops"])
        cols = st.columns(3)
        for i, (col, r) in enumerate(zip(cols, results)):
            with col:
                medal = ["🥇", "🥈", "🥉"][i] if i < 3 else "🌱"
                profit_html = ""
                if r["profit"]:
                    profit_html = f"<div>💰 {t['est_profit']}: ₹{r['profit']['profit_per_ha_inr']:,.0f}</div>"
                st.markdown(f"""
                <div class="krishi-card">
                    <div class="krishi-badge">{medal} {t['confidence']}: {r['confidence']}%</div>
                    <h3 style="margin:6px 0;">{r['crop'].title()}</h3>
                    {profit_html}
                </div>
                """, unsafe_allow_html=True)

        st.markdown("### " + t["why_crop"])
        tabs = st.tabs([r["crop"].title() for r in results])
        for tab, r in zip(tabs, results):
            with tab:
                if r["drivers"]:
                    for d in r["drivers"]:
                        direction = t["increases"] if d["impact"] > 0 else t["decreases"]
                        icon = "🔼" if d["impact"] > 0 else "🔽"
                        st.write(f"{icon} **{d['feature']}** {direction} — {t['impact']}: `{d['impact']}`")
                else:
                    st.info(t["no_shap"])

        col_a, col_b = st.columns(2)

        with col_a:
            st.markdown("### " + t["profit_compare"])
            profit_df = pd.DataFrame([
                {"Crop": r["crop"].title(), "Profit": r["profit"]["profit_per_ha_inr"]}
                for r in results if r["profit"]
            ])
            if not profit_df.empty:
                fig = go.Figure(go.Bar(
                    x=profit_df["Crop"], y=profit_df["Profit"],
                    marker_color=["#2ecc71", "#27ae60", "#1e8449"][:len(profit_df)],
                    text=profit_df["Profit"].apply(lambda v: f"₹{v:,.0f}"),
                    textposition="outside",
                ))
                fig.update_layout(
                    yaxis_title=t["profit_ylabel"],
                    plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                    font_color="#eaf5ec", height=360,
                )
                st.plotly_chart(fig, use_container_width=True)

        with col_b:
            st.markdown("### " + t["input_snapshot"])
            radar_fig = go.Figure()
            vals = [N, P, K, temperature, humidity, ph, rainfall]
            labels = ["N", "P", "K", "Temp", "Humidity", "pH", "Rainfall"]
            norm = [v / m for v, m in zip(vals, [200, 200, 200, 50, 100, 14, 400])]
            radar_fig.add_trace(go.Scatterpolar(
                r=norm + [norm[0]], theta=labels + [labels[0]],
                fill="toself", line_color="#2ecc71",
            ))
            radar_fig.update_layout(
                polar=dict(
                    bgcolor="rgba(0,0,0,0)",
                    radialaxis=dict(visible=True, range=[0, 1], showticklabels=False, gridcolor="rgba(255,255,255,0.15)"),
                    angularaxis=dict(gridcolor="rgba(255,255,255,0.15)", color="#cfe9d8"),
                ),
                paper_bgcolor="rgba(0,0,0,0)", font_color="#eaf5ec",
                height=360, showlegend=False, margin=dict(t=20, b=20),
            )
            st.plotly_chart(radar_fig, use_container_width=True)

        report_rows = []
        for r in results:
            row = {"crop": r["crop"], "confidence_%": r["confidence"]}
            if r["profit"]:
                row.update(r["profit"])
            report_rows.append(row)
        report_df = pd.DataFrame(report_rows)
        csv_buf = io.StringIO()
        report_df.to_csv(csv_buf, index=False)
        st.download_button(t["download_csv"], data=csv_buf.getvalue(),
                            file_name="krishiai_recommendation.csv", mime="text/csv")
    else:
        st.info(t["empty_state"])

# ----------------------------------------------------------------------------
# PAGE: COMPARE CROPS
# ----------------------------------------------------------------------------
elif st.session_state.page == "compare":
    st.subheader(t["compare_title"])
    st.caption(t["compare_caption"])

    df = _market_df.reset_index().rename(columns={"label": "Crop"})
    df["Crop"] = df["Crop"].str.title()

    c1, c2 = st.columns([2, 1])
    with c1:
        sort_col = st.selectbox(t["sort_by"], options=["profit_per_ha_inr", "revenue_per_ha_inr", "price_per_kg_inr"])
    with c2:
        top_n = st.slider(t["top_n"], 5, len(df), min(10, len(df)))

    df_sorted = df.sort_values(sort_col, ascending=False).head(top_n)

    fig = px.bar(
        df_sorted, x="Crop", y="profit_per_ha_inr",
        color="profit_per_ha_inr", color_continuous_scale=["#12401f", "#2ecc71"],
        labels={"profit_per_ha_inr": t["profit_ylabel"]},
    )
    fig.update_layout(
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        font_color="#eaf5ec", height=450, coloraxis_showscale=False,
    )
    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(
        df_sorted.set_index("Crop")[["yield_per_ha_tonnes", "price_per_kg_inr", "cost_per_ha_inr",
                                      "revenue_per_ha_inr", "profit_per_ha_inr"]],
        use_container_width=True,
    )

# ----------------------------------------------------------------------------
# PAGE: DASHBOARD
# ----------------------------------------------------------------------------
elif st.session_state.page == "dashboard":
    st.subheader(t["dash_title"])
    st.caption(t["dash_caption"])

    df = _market_df.reset_index().rename(columns={"label": "Crop"})
    df["Crop"] = df["Crop"].str.title()

    most_profit = df.loc[df["profit_per_ha_inr"].idxmax()]
    highest_yield = df.loc[df["yield_per_ha_tonnes"].idxmax()]
    cheapest = df.loc[df["cost_per_ha_inr"].idxmin()]
    avg_profit = df["profit_per_ha_inr"].mean()

    k1, k2, k3, k4 = st.columns(4)
    for col, label, value in [
        (k1, t["dash_most_profit"], f"{most_profit['Crop']}  (₹{most_profit['profit_per_ha_inr']:,.0f})"),
        (k2, t["dash_highest_yield"], f"{highest_yield['Crop']}  ({highest_yield['yield_per_ha_tonnes']} t/ha)"),
        (k3, t["dash_cheapest"], f"{cheapest['Crop']}  (₹{cheapest['cost_per_ha_inr']:,.0f})"),
        (k4, t["dash_avg_profit"], f"₹{avg_profit:,.0f}"),
    ]:
        with col:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-label">{label.split('(')[0].strip() if '(' in label else label}</div>
                <div class="kpi-value">{value.split('(')[1].rstrip(')') if '(' in value else value}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("###")
    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown(f"#### {t['dash_top10']}")
        top10 = df.sort_values("profit_per_ha_inr", ascending=False).head(10)
        fig1 = px.bar(top10, x="profit_per_ha_inr", y="Crop", orientation="h",
                       color="profit_per_ha_inr", color_continuous_scale=["#12401f", "#2ecc71"])
        fig1.update_layout(
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            font_color="#eaf5ec", height=420, coloraxis_showscale=False,
            yaxis=dict(autorange="reversed"),
        )
        st.plotly_chart(fig1, use_container_width=True)

    with col_b:
        st.markdown(f"#### {t['dash_cost_vs_profit']}")
        fig2 = px.scatter(df, x="cost_per_ha_inr", y="profit_per_ha_inr", text="Crop",
                           size="yield_per_ha_tonnes", color="profit_per_ha_inr",
                           color_continuous_scale=["#12401f", "#2ecc71"])
        fig2.update_traces(textposition="top center")
        fig2.update_layout(
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            font_color="#eaf5ec", height=420, coloraxis_showscale=False,
        )
        st.plotly_chart(fig2, use_container_width=True)

# ----------------------------------------------------------------------------
# PAGE: HISTORY
# ----------------------------------------------------------------------------
elif st.session_state.page == "history":
    st.subheader(t["hist_title"])
    st.caption(t["hist_caption"])

    if not st.session_state.history:
        st.info(t["hist_empty"])
    else:
        hist_df = pd.DataFrame(st.session_state.history)
        st.dataframe(hist_df, use_container_width=True)

        fig = px.line(hist_df, y="confidence", markers=True,
                       labels={"index": "Prediction #", "confidence": t["confidence"]})
        fig.update_layout(
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            font_color="#eaf5ec", height=300,
        )
        st.plotly_chart(fig, use_container_width=True)

        if st.button(t["hist_clear"]):
            st.session_state.history = []
            st.rerun()

# ----------------------------------------------------------------------------
# PAGE: ABOUT
# ----------------------------------------------------------------------------
elif st.session_state.page == "about":
    st.subheader(t["about_title"])
    st.markdown(f'<div class="krishi-card">{t["about_body"]}</div>', unsafe_allow_html=True)