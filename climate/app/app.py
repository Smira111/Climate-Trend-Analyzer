"""
app.py  ·  Climate Trend Analyzer  ·  Streamlit Dashboard
----------------------------------------------------------
Run:  streamlit run app/app.py
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

from generate_data import generate_climate_data
from preprocess   import load_and_clean, engineer_features, get_annual_summary, detect_anomalies
from forecast     import linear_forecast, arima_forecast

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Climate Trend Analyzer",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# CUSTOM CSS  —  dark, scientific aesthetic with warm accent
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

/* ── Global ── */
html, body, [class*="css"] {
    font-family: 'Space Grotesk', sans-serif;
    background-color: #0a0f1a;
    color: #e8edf5;
}
.stApp { background-color: #0a0f1a; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1526 0%, #0a0f1a 100%);
    border-right: 1px solid #1e2d4a;
}
[data-testid="stSidebar"] .css-1d391kg { padding-top: 1rem; }

/* ── Metric cards ── */
[data-testid="metric-container"] {
    background: linear-gradient(135deg, #0d1526 0%, #111827 100%);
    border: 1px solid #1e3a5f;
    border-radius: 12px;
    padding: 1rem 1.2rem;
    box-shadow: 0 4px 24px rgba(0,150,255,0.08);
    transition: box-shadow 0.3s;
}
[data-testid="metric-container"]:hover {
    box-shadow: 0 4px 32px rgba(0,150,255,0.18);
}
[data-testid="stMetricLabel"] { color: #7b9ec4 !important; font-size: 0.78rem; letter-spacing: 0.08em; text-transform: uppercase; }
[data-testid="stMetricValue"] { color: #f0f6ff !important; font-size: 2rem !important; font-weight: 600; }
[data-testid="stMetricDelta"] { font-size: 0.85rem; }

/* ── Section headers ── */
.section-header {
    font-size: 1.05rem;
    font-weight: 600;
    color: #4fc3f7;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    margin: 2rem 0 0.8rem 0;
    padding-bottom: 0.4rem;
    border-bottom: 1px solid #1e3a5f;
}

/* ── Hero banner ── */
.hero {
    background: linear-gradient(135deg, #0d1f3c 0%, #0a1628 50%, #061020 100%);
    border: 1px solid #1e3a5f;
    border-radius: 16px;
    padding: 2rem 2.5rem;
    margin-bottom: 1.5rem;
    position: relative;
    overflow: hidden;
}
.hero::before {
    content: '';
    position: absolute;
    top: -50%; left: -20%;
    width: 300px; height: 300px;
    background: radial-gradient(circle, rgba(0,150,255,0.08) 0%, transparent 70%);
    pointer-events: none;
}
.hero-title {
    font-size: 2.4rem;
    font-weight: 700;
    background: linear-gradient(90deg, #4fc3f7 0%, #81d4fa 50%, #e0f7fa 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0;
    line-height: 1.1;
}
.hero-sub {
    color: #7b9ec4;
    font-size: 1rem;
    margin-top: 0.5rem;
    font-weight: 300;
}
.hero-badge {
    display: inline-block;
    background: rgba(79,195,247,0.1);
    border: 1px solid rgba(79,195,247,0.3);
    color: #4fc3f7;
    border-radius: 20px;
    padding: 0.2rem 0.8rem;
    font-size: 0.72rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    margin-bottom: 0.8rem;
}

/* ── Insight card ── */
.insight-card {
    background: linear-gradient(135deg, #0d1526, #111827);
    border: 1px solid #1e3a5f;
    border-left: 3px solid #4fc3f7;
    border-radius: 10px;
    padding: 1rem 1.2rem;
    margin: 0.5rem 0;
    font-size: 0.9rem;
    line-height: 1.6;
}
.insight-card .label {
    font-size: 0.72rem;
    color: #4fc3f7;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    margin-bottom: 0.3rem;
}

/* ── Anomaly badge ── */
.anomaly-hot  { color: #ff6b6b; font-weight: 600; }
.anomaly-cold { color: #74b9ff; font-weight: 600; }

/* ── Tab styling ── */
.stTabs [data-baseweb="tab-list"] {
    background: #0d1526;
    border-radius: 10px;
    padding: 4px;
    gap: 4px;
    border: 1px solid #1e3a5f;
}
.stTabs [data-baseweb="tab"] {
    background: transparent;
    border-radius: 8px;
    color: #7b9ec4;
    font-weight: 500;
    padding: 0.5rem 1.2rem;
}
.stTabs [aria-selected="true"] {
    background: #1e3a5f !important;
    color: #4fc3f7 !important;
}

/* ── Slider ── */
.stSlider [data-testid="stThumbValue"] { color: #4fc3f7; }

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: #0a0f1a; }
::-webkit-scrollbar-thumb { background: #1e3a5f; border-radius: 3px; }

/* ── Dataframe ── */
[data-testid="stDataFrame"] { border: 1px solid #1e3a5f; border-radius: 10px; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# PLOTLY TEMPLATE
# ─────────────────────────────────────────────────────────────────────────────
PLOT_LAYOUT = dict(
    paper_bgcolor="#0a0f1a",
    plot_bgcolor="#0d1526",
    font=dict(family="Space Grotesk", color="#e8edf5", size=12),
    xaxis=dict(gridcolor="#1e2d4a", zerolinecolor="#1e2d4a", showgrid=True),
    yaxis=dict(gridcolor="#1e2d4a", zerolinecolor="#1e2d4a", showgrid=True),
    legend=dict(bgcolor="rgba(13,21,38,0.8)", bordercolor="#1e3a5f", borderwidth=1),
    margin=dict(l=50, r=20, t=50, b=40),
    hovermode="x unified",
)

# ─────────────────────────────────────────────────────────────────────────────
# DATA LOADING (cached)
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    df_raw  = generate_climate_data(1964, 2023)
    df      = engineer_features(df_raw)
    annual  = get_annual_summary(df)
    return df, annual

df, annual = load_data()

# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 1rem 0;'>
        <div style='font-size:2.5rem'>🌍</div>
        <div style='font-size:1rem; font-weight:700; color:#4fc3f7; letter-spacing:0.1em'>CLIMATE ANALYZER</div>
        <div style='font-size:0.72rem; color:#7b9ec4; margin-top:0.2rem'>Data Science Portfolio Project</div>
    </div>
    <hr style='border-color:#1e3a5f; margin: 0.5rem 0 1rem 0'>
    """, unsafe_allow_html=True)

    st.markdown("**📅 Time Range**")
    year_range = st.slider(
        "Select year range",
        min_value=int(df["Year"].min()),
        max_value=int(df["Year"].max()),
        value=(1980, 2023),
        label_visibility="collapsed"
    )

    st.markdown("**📊 Variable**")
    variable = st.selectbox(
        "Primary variable",
        ["Temperature", "CO2_ppm", "Rainfall_mm", "Humidity_pct", "Sea_Level_mm"],
        format_func=lambda x: {
            "Temperature":  "🌡 Temperature (°C)",
            "CO2_ppm":      "💨 CO₂ Concentration (ppm)",
            "Rainfall_mm":  "🌧 Rainfall (mm)",
            "Humidity_pct": "💧 Humidity (%)",
            "Sea_Level_mm": "🌊 Sea Level Rise (mm)",
        }[x],
        label_visibility="collapsed"
    )

    st.markdown("**⚙️ Forecast Settings**")
    forecast_years = st.slider("Years to forecast", 5, 20, 10)
    show_ci = st.toggle("Show confidence interval", value=True)

    st.markdown("**🔍 Anomaly Threshold (σ)**")
    z_thresh = st.slider("Z-score threshold", 1.5, 3.5, 2.0, 0.1)

    st.markdown("<hr style='border-color:#1e3a5f; margin:1rem 0'>", unsafe_allow_html=True)
    st.markdown("""
    <div style='font-size:0.72rem; color:#7b9ec4; line-height:1.8'>
    <b style='color:#4fc3f7'>Dataset:</b> Synthetic (60 yrs)<br>
    <b style='color:#4fc3f7'>Records:</b> 720 monthly rows<br>
    <b style='color:#4fc3f7'>Variables:</b> 11 climate indicators<br>
    <b style='color:#4fc3f7'>Models:</b> LinReg · ARIMA
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# FILTER DATA
# ─────────────────────────────────────────────────────────────────────────────
mask    = (df["Year"] >= year_range[0]) & (df["Year"] <= year_range[1])
df_f    = df[mask].copy()
ann_f   = annual[(annual["Year"] >= year_range[0]) & (annual["Year"] <= year_range[1])].copy()
anomalies = detect_anomalies(df_f, z_threshold=z_thresh)

# ─────────────────────────────────────────────────────────────────────────────
# HERO BANNER
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(f"""
<div class="hero">
    <div class="hero-badge">🌍 Environmental Intelligence Dashboard</div>
    <div class="hero-title">Climate Trend Analyzer</div>
    <div class="hero-sub">
        Analyzing {year_range[1] - year_range[0]} years of climate signals · {len(df_f):,} monthly records ·
        Temperature, CO₂, Rainfall, Sea Level &amp; Anomaly Detection
    </div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# KPI METRICS
# ─────────────────────────────────────────────────────────────────────────────
col1, col2, col3, col4, col5, col6 = st.columns(6)

first_decade = ann_f[ann_f["Year"] <= year_range[0] + 5]["Avg_Temp"].mean()
last_decade  = ann_f[ann_f["Year"] >= year_range[1] - 5]["Avg_Temp"].mean()
temp_change  = last_decade - first_decade

co2_start = ann_f["Avg_CO2"].iloc[0]  if len(ann_f) else 0
co2_end   = ann_f["Avg_CO2"].iloc[-1] if len(ann_f) else 0

with col1:
    st.metric("🌡 Avg Temp",    f"{df_f['Temperature'].mean():.2f}°C",     f"+{temp_change:.2f}°C trend")
with col2:
    st.metric("📈 Warming",     f"+{temp_change:.2f}°C",                   f"{year_range[0]}–{year_range[1]}")
with col3:
    st.metric("💨 CO₂ Today",   f"{co2_end:.0f} ppm",                      f"+{co2_end - co2_start:.0f} ppm")
with col4:
    st.metric("🌧 Avg Rainfall", f"{df_f['Rainfall_mm'].mean():.1f} mm",   "per month")
with col5:
    st.metric("🌊 Sea Rise",    f"{df_f['Sea_Level_mm'].max():.1f} mm",    "from baseline")
with col6:
    st.metric("⚠️ Anomalies",   f"{len(anomalies)}",                       f">{z_thresh:.1f}σ events")

st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📈 Trend Analysis",
    "🔥 Anomaly Detection",
    "🌦 Multi-Variable",
    "📅 Seasonal Patterns",
    "🔮 Forecasting",
    "📋 Data Explorer",
])

# ── colour helpers ──
VAR_COLOR = {
    "Temperature":  "#ff7043",
    "CO2_ppm":      "#ab47bc",
    "Rainfall_mm":  "#42a5f5",
    "Humidity_pct": "#26c6da",
    "Sea_Level_mm": "#26a69a",
}
VAR_LABEL = {
    "Temperature":  "Temperature (°C)",
    "CO2_ppm":      "CO₂ (ppm)",
    "Rainfall_mm":  "Rainfall (mm)",
    "Humidity_pct": "Humidity (%)",
    "Sea_Level_mm": "Sea Level Rise (mm)",
}

# ═══════════════════════════════════════════════════════════════════
# TAB 1 — TREND ANALYSIS
# ═══════════════════════════════════════════════════════════════════
with tab1:
    st.markdown('<div class="section-header">Long-Term Trend Analysis</div>', unsafe_allow_html=True)

    # Monthly line + rolling average
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df_f["Date"], y=df_f[variable],
        mode="lines", name="Monthly",
        line=dict(color=VAR_COLOR[variable], width=1, dash="dot"),
        opacity=0.4,
    ))
    roll_col = f"{variable.split('_')[0]}_Rolling12" if f"{variable.split('_')[0]}_Rolling12" in df_f.columns else None
    if roll_col:
        fig.add_trace(go.Scatter(
            x=df_f["Date"], y=df_f[roll_col],
            mode="lines", name="12-Month Avg",
            line=dict(color=VAR_COLOR[variable], width=2.5),
        ))

    # Annotate max & min
    max_row = df_f.loc[df_f[variable].idxmax()]
    min_row = df_f.loc[df_f[variable].idxmin()]
    fig.add_annotation(x=max_row["Date"], y=max_row[variable],
        text=f"Peak: {max_row[variable]:.1f}", showarrow=True, arrowhead=2,
        bgcolor="#1e3a5f", font=dict(color="#ff7043"), arrowcolor="#ff7043")
    fig.add_annotation(x=min_row["Date"], y=min_row[variable],
        text=f"Min: {min_row[variable]:.1f}", showarrow=True, arrowhead=2,
        bgcolor="#1e3a5f", font=dict(color="#42a5f5"), arrowcolor="#42a5f5")

    fig.update_layout(**PLOT_LAYOUT,
        title=dict(text=f"{VAR_LABEL[variable]} — Monthly & Rolling Average", font=dict(size=15, color="#4fc3f7")),
        height=420, xaxis_title="Date", yaxis_title=VAR_LABEL[variable])
    st.plotly_chart(fig, use_container_width=True)

    # Annual bar + line combo
    col_a, col_b = st.columns(2)
    with col_a:
        fig2 = go.Figure()
        bar_col = {"Temperature": "Avg_Temp", "CO2_ppm": "Avg_CO2",
                   "Rainfall_mm": "Total_Rainfall", "Humidity_pct": "Avg_Humidity",
                   "Sea_Level_mm": "Sea_Level_End"}.get(variable, "Avg_Temp")
        fig2.add_trace(go.Bar(
            x=ann_f["Year"], y=ann_f[bar_col],
            marker_color=VAR_COLOR[variable], opacity=0.7, name="Annual",
        ))
        fig2.update_layout(**PLOT_LAYOUT, height=320, title=dict(text="Annual Summary", font=dict(size=13, color="#4fc3f7")),
                           xaxis_title="Year", yaxis_title=VAR_LABEL[variable])
        st.plotly_chart(fig2, use_container_width=True)

    with col_b:
        # Decade box-plots for temperature
        fig3 = px.box(df_f, x="Decade", y="Temperature", color="Decade",
                      color_discrete_sequence=px.colors.sequential.Plasma_r)
        fig3.update_layout(**PLOT_LAYOUT, height=320, showlegend=False,
                           title=dict(text="Temperature Distribution by Decade", font=dict(size=13, color="#4fc3f7")),
                           xaxis_title="Decade", yaxis_title="Temperature (°C)")
        st.plotly_chart(fig3, use_container_width=True)

    # Key insight
    slope = np.polyfit(ann_f["Year"], ann_f["Avg_Temp"], 1)[0]
    st.markdown(f"""
    <div class="insight-card">
        <div class="label">📌 Trend Insight</div>
        Temperature is rising at <b>{slope:.4f}°C/year</b> ({slope*10:.3f}°C per decade) over the selected period.
        A total warming of <b>+{temp_change:.2f}°C</b> is observed from {year_range[0]} to {year_range[1]},
        consistent with global climate change projections by IPCC.
    </div>
    """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════
# TAB 2 — ANOMALY DETECTION
# ═══════════════════════════════════════════════════════════════════
with tab2:
    st.markdown('<div class="section-header">Climate Anomaly Detection</div>', unsafe_allow_html=True)

    mean_t = df_f["Temperature"].mean()
    std_t  = df_f["Temperature"].std()

    fig = go.Figure()
    # Normal points
    normal = df_f[df_f["Is_Anomaly"] == 0]
    fig.add_trace(go.Scatter(
        x=normal["Date"], y=normal["Temperature"],
        mode="markers", name="Normal",
        marker=dict(color="#42a5f5", size=4, opacity=0.5),
    ))
    # Anomalies
    hot  = anomalies[anomalies["Temp_Anomaly"] > 0]
    cold = anomalies[anomalies["Temp_Anomaly"] < 0]
    fig.add_trace(go.Scatter(
        x=hot["Date"], y=hot["Temperature"],
        mode="markers", name="Hot Anomaly",
        marker=dict(color="#ff5252", size=9, symbol="triangle-up",
                    line=dict(color="#ff1744", width=1)),
    ))
    fig.add_trace(go.Scatter(
        x=cold["Date"], y=cold["Temperature"],
        mode="markers", name="Cold Anomaly",
        marker=dict(color="#40c4ff", size=9, symbol="triangle-down",
                    line=dict(color="#00b0ff", width=1)),
    ))
    # Threshold bands
    for mult, lbl, clr in [(z_thresh, f"+{z_thresh}σ", "#ff5252"), (-z_thresh, f"-{z_thresh}σ", "#40c4ff")]:
        fig.add_hline(y=mean_t + mult * std_t, line_dash="dash",
                      line_color=clr, opacity=0.6, annotation_text=lbl,
                      annotation_font_color=clr)
    fig.add_hline(y=mean_t, line_dash="dot", line_color="#ffffff", opacity=0.3, annotation_text="μ")

    fig.update_layout(**PLOT_LAYOUT, height=430,
        title=dict(text=f"Anomaly Detection · Z-threshold = ±{z_thresh}σ", font=dict(size=15, color="#4fc3f7")),
        xaxis_title="Date", yaxis_title="Temperature (°C)")
    st.plotly_chart(fig, use_container_width=True)

    col_a, col_b = st.columns([1, 1])
    with col_a:
        # Annual anomaly count bar
        ann_anomaly = df_f.groupby("Year")["Is_Anomaly"].sum().reset_index()
        fig2 = px.bar(ann_anomaly, x="Year", y="Is_Anomaly",
                      color="Is_Anomaly", color_continuous_scale="Reds",
                      labels={"Is_Anomaly": "Anomaly Count"})
        fig2.update_layout(**PLOT_LAYOUT, height=300, coloraxis_showscale=False,
                           title=dict(text="Annual Anomaly Frequency", font=dict(size=13, color="#4fc3f7")))
        st.plotly_chart(fig2, use_container_width=True)

    with col_b:
        if len(anomalies) > 0:
            top_anom = anomalies.nlargest(10, "Temp_Anomaly")[["Date", "Temperature", "Temp_Anomaly", "Z_Score"]].copy()
            top_anom["Date"] = top_anom["Date"].dt.strftime("%b %Y")
            top_anom.columns = ["Date", "Temp (°C)", "Anomaly (°C)", "Z-Score"]
            st.markdown('<div class="section-header" style="font-size:0.85rem">Top 10 Hot Anomaly Events</div>', unsafe_allow_html=True)
            st.dataframe(top_anom.reset_index(drop=True), height=260, use_container_width=True)

    st.markdown(f"""
    <div class="insight-card">
        <div class="label">⚠️ Anomaly Summary</div>
        Detected <b>{len(anomalies)}</b> anomalous months out of <b>{len(df_f)}</b> total
        (<b>{len(anomalies)/len(df_f)*100:.1f}%</b>).
        <span class="anomaly-hot">Hot anomalies: {len(hot)}</span> &nbsp;|&nbsp;
        <span class="anomaly-cold">Cold anomalies: {len(cold)}</span>.
        These events correspond to potential El Niño/La Niña cycles and extreme climate episodes.
    </div>
    """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════
# TAB 3 — MULTI-VARIABLE ANALYSIS
# ═══════════════════════════════════════════════════════════════════
with tab3:
    st.markdown('<div class="section-header">Multi-Variable Climate Comparison</div>', unsafe_allow_html=True)

    # 4-panel dashboard
    fig = make_subplots(rows=2, cols=2, subplot_titles=[
        "🌡 Temperature (°C)", "💨 CO₂ Concentration (ppm)",
        "🌧 Monthly Rainfall (mm)", "🌊 Sea Level Rise (mm)"
    ], vertical_spacing=0.12, horizontal_spacing=0.08)

    configs = [
        ("Temperature", "#ff7043", "Temp_Rolling12", 1, 1),
        ("CO2_ppm",     "#ab47bc", "CO2_Rolling12",  1, 2),
        ("Rainfall_mm", "#42a5f5", "Rain_Rolling12",  2, 1),
        ("Sea_Level_mm","#26a69a", None,               2, 2),
    ]
    for var, clr, roll, r, c in configs:
        fig.add_trace(go.Scatter(x=df_f["Date"], y=df_f[var],
            mode="lines", line=dict(color=clr, width=1), opacity=0.35, showlegend=False), row=r, col=c)
        if roll and roll in df_f.columns:
            fig.add_trace(go.Scatter(x=df_f["Date"], y=df_f[roll],
                mode="lines", line=dict(color=clr, width=2.2), name=var, showlegend=False), row=r, col=c)
        else:
            fig.add_trace(go.Scatter(x=df_f["Date"], y=df_f[var],
                mode="lines", line=dict(color=clr, width=2), showlegend=False), row=r, col=c)

    fig.update_layout(**PLOT_LAYOUT, height=560,
        title=dict(text="Climate Variables Overview", font=dict(size=15, color="#4fc3f7")))
    for ax in fig.layout:
        if ax.startswith("xaxis") or ax.startswith("yaxis"):
            fig.layout[ax].update(gridcolor="#1e2d4a", zerolinecolor="#1e2d4a")
    st.plotly_chart(fig, use_container_width=True)

    # Correlation heatmap
    col_a, col_b = st.columns(2)
    with col_a:
        corr_vars = ["Temperature", "CO2_ppm", "Rainfall_mm", "Humidity_pct", "Sea_Level_mm"]
        corr = df_f[corr_vars].corr().round(3)
        fig_h = px.imshow(corr, text_auto=True, color_continuous_scale="RdBu_r",
                          zmin=-1, zmax=1, aspect="auto")
        fig_h.update_layout(**PLOT_LAYOUT, height=350,
            title=dict(text="Correlation Matrix", font=dict(size=13, color="#4fc3f7")),
            coloraxis_colorbar=dict(tickfont=dict(color="#e8edf5")))
        st.plotly_chart(fig_h, use_container_width=True)

    with col_b:
        fig_s = px.scatter(df_f, x="CO2_ppm", y="Temperature",
                           color="Year", color_continuous_scale="Plasma",
                           opacity=0.6, size_max=6,
                           labels={"CO2_ppm": "CO₂ (ppm)", "Temperature": "Temp (°C)"})
        fig_s.update_layout(**PLOT_LAYOUT, height=350,
            title=dict(text="CO₂ vs Temperature", font=dict(size=13, color="#4fc3f7")))
        st.plotly_chart(fig_s, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════
# TAB 4 — SEASONAL PATTERNS
# ═══════════════════════════════════════════════════════════════════
with tab4:
    st.markdown('<div class="section-header">Seasonal & Monthly Climate Patterns</div>', unsafe_allow_html=True)

    col_a, col_b = st.columns(2)
    with col_a:
        # Monthly avg temperature heatmap
        pivot = df_f.pivot_table(index="Month", columns="Year", values="Temperature", aggfunc="mean")
        fig_hm = px.imshow(pivot, color_continuous_scale="RdBu_r", aspect="auto",
                           labels=dict(color="°C"),
                           y=["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"])
        fig_hm.update_layout(**PLOT_LAYOUT, height=420,
            title=dict(text="Monthly Temperature Heatmap (Year × Month)", font=dict(size=13, color="#4fc3f7")))
        st.plotly_chart(fig_hm, use_container_width=True)

    with col_b:
        # Seasonal boxplot
        season_order = ["Winter", "Spring", "Summer", "Autumn"]
        season_colors = {"Winter": "#40c4ff", "Spring": "#a5d6a7", "Summer": "#ff8a65", "Autumn": "#ffcc80"}
        fig_box = px.box(df_f, x="Season", y="Temperature", color="Season",
                         category_orders={"Season": season_order},
                         color_discrete_map=season_colors)
        fig_box.update_layout(**PLOT_LAYOUT, height=420, showlegend=False,
            title=dict(text="Temperature Distribution by Season", font=dict(size=13, color="#4fc3f7")))
        st.plotly_chart(fig_box, use_container_width=True)

    # Monthly average line (climate fingerprint)
    monthly_avg = df_f.groupby("Month")[["Temperature", "Rainfall_mm"]].mean().reset_index()
    month_names = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
    monthly_avg["Month_Name"] = monthly_avg["Month"].apply(lambda m: month_names[m-1])

    fig_fin = make_subplots(specs=[[{"secondary_y": True}]])
    fig_fin.add_trace(go.Bar(x=monthly_avg["Month_Name"], y=monthly_avg["Rainfall_mm"],
        name="Avg Rainfall (mm)", marker_color="rgba(66,165,245,0.5)", opacity=0.7), secondary_y=False)
    fig_fin.add_trace(go.Scatter(x=monthly_avg["Month_Name"], y=monthly_avg["Temperature"],
        mode="lines+markers", name="Avg Temperature (°C)",
        line=dict(color="#ff7043", width=2.5), marker=dict(size=8)), secondary_y=True)
    fig_fin.update_layout(**PLOT_LAYOUT, height=360,
        title=dict(text="Climate Fingerprint — Average Monthly Temp & Rainfall", font=dict(size=13, color="#4fc3f7")))
    fig_fin.update_yaxes(title_text="Rainfall (mm)", secondary_y=False,
        gridcolor="#1e2d4a", color="#42a5f5")
    fig_fin.update_yaxes(title_text="Temperature (°C)", secondary_y=True,
        gridcolor="rgba(0,0,0,0)", color="#ff7043")
    st.plotly_chart(fig_fin, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════
# TAB 5 — FORECASTING
# ═══════════════════════════════════════════════════════════════════
with tab5:
    st.markdown('<div class="section-header">Temperature Forecasting</div>', unsafe_allow_html=True)

    fc_result, model = linear_forecast(ann_f, years_ahead=forecast_years)

    hist = fc_result[fc_result["Type"] == "Historical"]
    fct  = fc_result[fc_result["Type"] == "Forecast"]

    fig = go.Figure()
    # Historical scatter
    fig.add_trace(go.Scatter(
        x=hist["Year"], y=hist["Temp"],
        mode="markers", name="Historical Avg",
        marker=dict(color="#ff7043", size=6, opacity=0.6),
    ))
    # Regression line on history
    fig.add_trace(go.Scatter(
        x=hist["Year"], y=hist["Predicted"],
        mode="lines", name="Regression Fit",
        line=dict(color="#ffcc02", width=2),
    ))
    # Forecast line
    fig.add_trace(go.Scatter(
        x=fct["Year"], y=fct["Predicted"],
        mode="lines+markers", name=f"{forecast_years}-Year Forecast",
        line=dict(color="#4fc3f7", width=2.5, dash="dash"),
        marker=dict(size=7, symbol="diamond"),
    ))
    if show_ci:
        std_residual = np.std(hist["Temp"].values - hist["Predicted"].values)
        fig.add_trace(go.Scatter(
            x=pd.concat([fct["Year"], fct["Year"][::-1]]),
            y=pd.concat([fct["Predicted"] + 2*std_residual, (fct["Predicted"] - 2*std_residual)[::-1]]),
            fill="toself", fillcolor="rgba(79,195,247,0.1)",
            line=dict(color="rgba(0,0,0,0)"), name="95% CI",
        ))

    # Vertical divider
    fig.add_vline(x=ann_f["Year"].max(), line_dash="dot", line_color="#7b9ec4", opacity=0.6,
                  annotation_text="Forecast →", annotation_font_color="#7b9ec4")

    fig.update_layout(**PLOT_LAYOUT, height=460,
        title=dict(text=f"Temperature Forecast to {ann_f['Year'].max() + forecast_years} · Linear Regression",
                   font=dict(size=15, color="#4fc3f7")),
        xaxis_title="Year", yaxis_title="Temperature (°C)")
    st.plotly_chart(fig, use_container_width=True)

    # Model stats
    col_a, col_b, col_c = st.columns(3)
    r2    = fc_result["R2"].iloc[0]
    slope = fc_result["Slope"].iloc[0]
    end_t = fct["Predicted"].iloc[-1]
    with col_a:
        st.metric("Model R²", f"{r2:.4f}", "Goodness of fit")
    with col_b:
        st.metric("Warming Rate", f"+{slope:.4f}°C/yr", f"{slope*10:.3f}°C/decade")
    with col_c:
        st.metric(f"Forecast {ann_f['Year'].max() + forecast_years}", f"{end_t:.2f}°C",
                  f"+{end_t - hist['Temp'].mean():.2f}°C from mean")

    # ARIMA section
    st.markdown('<div class="section-header" style="font-size:0.85rem">ARIMA Monthly Forecast (Next 36 Months)</div>',
                unsafe_allow_html=True)
    with st.spinner("Running ARIMA model..."):
        arima_fc = arima_forecast(df_f[["Date", "Temperature"]], periods=36)

    if arima_fc is not None:
        fig_ar = go.Figure()
        fig_ar.add_trace(go.Scatter(
            x=df_f["Date"].tail(60), y=df_f["Temperature"].tail(60),
            mode="lines", name="Historical", line=dict(color="#ff7043", width=1.5),
        ))
        fig_ar.add_trace(go.Scatter(
            x=arima_fc["Date"], y=arima_fc["Forecast"],
            mode="lines", name="ARIMA Forecast", line=dict(color="#4fc3f7", width=2),
        ))
        if show_ci:
            fig_ar.add_traces([
                go.Scatter(x=arima_fc["Date"], y=arima_fc["Upper_CI"],
                    line=dict(width=0), showlegend=False),
                go.Scatter(x=arima_fc["Date"], y=arima_fc["Lower_CI"],
                    fill="tonexty", fillcolor="rgba(79,195,247,0.12)",
                    line=dict(width=0), name="95% CI"),
            ])
        fig_ar.update_layout(**PLOT_LAYOUT, height=340,
            title=dict(text="ARIMA(1,1,1)(1,1,1)₁₂ — 36-Month Forecast", font=dict(size=13, color="#4fc3f7")),
            xaxis_title="Date", yaxis_title="Temperature (°C)")
        st.plotly_chart(fig_ar, use_container_width=True)
    else:
        st.info("Install `statsmodels` to enable ARIMA forecasting.")

    st.markdown(f"""
    <div class="insight-card">
        <div class="label">🔮 Forecast Insight</div>
        The linear regression model (R² = {r2:.3f}) projects temperatures rising at
        <b>{slope*10:.3f}°C per decade</b>. By {ann_f['Year'].max() + forecast_years},
        the annual average temperature is expected to reach approximately <b>{end_t:.2f}°C</b>,
        representing significant long-term warming consistent with IPCC AR6 projections.
    </div>
    """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════
# TAB 6 — DATA EXPLORER
# ═══════════════════════════════════════════════════════════════════
with tab6:
    st.markdown('<div class="section-header">Raw Data Explorer</div>', unsafe_allow_html=True)

    col_a, col_b = st.columns([2, 1])
    with col_a:
        show_cols = st.multiselect("Select columns to display",
            options=["Date","Year","Month","Temperature","CO2_ppm","Rainfall_mm",
                     "Humidity_pct","Sea_Level_mm","Extreme_Heat_Days","Is_Anomaly","Season","Decade"],
            default=["Date","Temperature","CO2_ppm","Rainfall_mm","Sea_Level_mm","Is_Anomaly"])
    with col_b:
        n_rows = st.slider("Rows to show", 10, 200, 50)

    st.dataframe(
        df_f[show_cols].head(n_rows).style.background_gradient(
            subset=["Temperature"] if "Temperature" in show_cols else [],
            cmap="RdYlBu_r"
        ),
        use_container_width=True, height=400
    )

    col_x, col_y = st.columns(2)
    with col_x:
        st.markdown('<div class="section-header" style="font-size:0.85rem">Annual Summary Table</div>', unsafe_allow_html=True)
        st.dataframe(ann_f.style.background_gradient(subset=["Avg_Temp"], cmap="Reds"),
                     use_container_width=True, height=350)
    with col_y:
        st.markdown('<div class="section-header" style="font-size:0.85rem">Descriptive Statistics</div>', unsafe_allow_html=True)
        stats_cols = ["Temperature","CO2_ppm","Rainfall_mm","Humidity_pct","Sea_Level_mm"]
        st.dataframe(df_f[stats_cols].describe().round(3), use_container_width=True, height=350)

    # Download
    csv_bytes = df_f.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️  Download Filtered Dataset (CSV)",
        data=csv_bytes,
        file_name=f"climate_data_{year_range[0]}_{year_range[1]}.csv",
        mime="text/csv",
    )

# ─────────────────────────────────────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<hr style='border-color:#1e3a5f; margin-top:3rem'>
<div style='text-align:center; color:#7b9ec4; font-size:0.78rem; padding:1rem 0; letter-spacing:0.05em'>
    🌍 <b style='color:#4fc3f7'>Climate Trend Analyzer</b> &nbsp;·&nbsp;
    Data Science Portfolio Project &nbsp;·&nbsp;
    Built with Python · Streamlit · Plotly · Scikit-learn · Statsmodels &nbsp;·&nbsp;
    Synthetic dataset simulating 1964–2023 climate signals
</div>
""", unsafe_allow_html=True)
