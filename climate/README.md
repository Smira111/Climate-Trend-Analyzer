# 🌍 Climate Trend Analyzer

<div align="center">

![Python](https://img.shields.io/badge/Python-3.9+-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-FF4B4B?logo=streamlit&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-Interactive-3F4F75?logo=plotly)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikit-learn)
![License](https://img.shields.io/badge/License-MIT-green)

**A full-stack data science project for analyzing 60 years of climate signals**  
*Temperature trends · CO₂ rise · Anomaly detection · Forecasting · Interactive Dashboard*

[📊 Live Demo](#how-to-run) · [📁 Dataset](#dataset) · [🔮 Forecasting](#forecasting) · [📝 Interview Q&A](#interview-preparation)

</div>

---

## 📌 Project Overview

The **Climate Trend Analyzer** is a production-grade data science project that processes and visualizes 60 years of synthetic climate data (1964–2023). It uncovers long-term warming trends, seasonal patterns, climate anomalies, and forecasts future temperature trajectories.

This project demonstrates skills directly applicable to roles in:
- **Data Analyst** / **Data Scientist**
- **Environmental Data Analyst**
- **Research Analyst**
- **Business Intelligence Analyst**

---

## 🎯 Problem Statement

Climate change is one of the most critical challenges of our time. Organizations like NASA, NOAA, UN, and climate-tech startups need data scientists who can:

- Extract trends from decades of time-series data
- Detect climate anomalies (El Niño, droughts, heatwaves)
- Forecast future climate trajectories using ML models
- Communicate findings through impactful interactive dashboards

This project simulates exactly that workflow — end to end.

---

## 🏭 Industry Relevance

| Sector | Application |
|--------|-------------|
| **Agritech** | Rainfall & drought forecasting for crop planning |
| **Energy** | Temperature trend analysis for demand management |
| **Insurance** | Climate risk scoring for asset pricing |
| **Urban Planning** | Sea-level and heatwave data for infrastructure |
| **Policy & Research** | IPCC-style trend reporting and anomaly alerts |

> The climate analytics market is projected to reach **$8.6B by 2030** (CAGR 18.4%).

---

## 🛠 Tech Stack

| Category | Tool |
|----------|------|
| Language | Python 3.9+ |
| Dashboard | Streamlit + Plotly |
| Data | Pandas · NumPy |
| ML / Stats | Scikit-learn · Statsmodels |
| Visualization | Plotly · Seaborn · Matplotlib |
| Forecasting | Linear Regression · ARIMA(1,1,1)(1,1,1)₁₂ |

---

## 🏗 Architecture

```
[Synthetic Dataset Generator]
         │
         ▼
[Data Preprocessing & Feature Engineering]
  ├── Missing value handling
  ├── Date parsing & sorting
  ├── Rolling averages (12-month)
  ├── Season / Decade labels
  └── Anomaly flagging (Z-score)
         │
         ▼
[Analysis Modules]
  ├── Trend Analysis      (annual warming, decade comparison)
  ├── Anomaly Detection   (Z-score threshold, El Niño events)
  ├── Multi-Variable EDA  (correlation matrix, CO₂ vs Temp)
  ├── Seasonal Patterns   (heatmap, climate fingerprint)
  └── Forecasting         (Linear Regression + ARIMA)
         │
         ▼
[Streamlit Dashboard]  ← Interactive, dark-themed, 6 analysis tabs
```

---

## 📁 Folder Structure

```
Climate-Trend-Analyzer/
│
├── data/                        # Generated datasets
│   ├── climate_data.csv         # 720-row monthly climate data
│   └── annual_summary.csv       # Year-level aggregated stats
│
├── src/                         # Core Python modules
│   ├── generate_data.py         # Synthetic dataset generator
│   ├── preprocess.py            # Cleaning & feature engineering
│   └── forecast.py              # Linear Regression & ARIMA models
│
├── app/
│   └── app.py                   # Streamlit dashboard (main UI)
│
├── outputs/                     # Analysis outputs
│   └── anomalies.csv            # Detected climate anomaly records
│
├── images/                      # Screenshots for README / proof
├── notebooks/                   # Jupyter notebooks (optional EDA)
├── reports/                     # Generated PDF/HTML reports
├── docs/                        # Documentation
│
├── main.py                      # Run pipeline without dashboard
├── requirements.txt             # Python dependencies
├── .gitignore
└── README.md
```

---

## ⚙️ Installation

### Windows
```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/Climate-Trend-Analyzer.git
cd Climate-Trend-Analyzer

# 2. Create virtual environment
python -m venv venv
venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

### Mac / Linux
```bash
git clone https://github.com/YOUR_USERNAME/Climate-Trend-Analyzer.git
cd Climate-Trend-Analyzer
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

---

## 📊 Dataset

| Field | Description |
|-------|-------------|
| `Date` | Monthly timestamp (1964-01 to 2023-12) |
| `Temperature` | Global average temperature (°C) |
| `CO2_ppm` | CO₂ concentration (ppm) |
| `Rainfall_mm` | Monthly rainfall (mm) |
| `Humidity_pct` | Relative humidity (%) |
| `Sea_Level_mm` | Sea level rise from 1964 baseline (mm) |
| `Extreme_Heat_Days` | Count of extreme heat days per month |
| `Is_Anomaly` | Binary flag (Z-score > 2σ) |

**Source**: Synthetically generated with realistic parameters derived from NASA/NOAA climate baselines.

---

## ▶️ How to Run

### Option 1: Full Dashboard (Recommended)
```bash
streamlit run app/app.py
```
Opens at `http://localhost:8501`

### Option 2: Pipeline Only
```bash
python main.py
```
Generates datasets, runs analysis, prints summary to terminal.

---

## 🎛 Dashboard Features

| Tab | Content |
|-----|---------|
| 📈 Trend Analysis | Monthly line chart, rolling avg, annual bar, decade box plots |
| 🔥 Anomaly Detection | Z-score scatter, hot/cold events, annual anomaly frequency |
| 🌦 Multi-Variable | 4-panel overview, correlation heatmap, CO₂ vs Temp scatter |
| 📅 Seasonal Patterns | Monthly heatmap, seasonal box plots, climate fingerprint |
| 🔮 Forecasting | Linear regression + ARIMA 36-month forecast with CI |
| 📋 Data Explorer | Filterable table, stats summary, CSV download |

**Sidebar Controls**: Year range slider · Variable selector · Forecast horizon · Z-score threshold · Confidence interval toggle

---

## 📈 Key Results

- **Warming Trend**: +0.023°C/year (+0.23°C/decade) over 60 years
- **CO₂ Rise**: 318 ppm (1964) → 464 ppm (2023), acceleration detected
- **Sea Level**: +61 mm rise from 1964 baseline
- **Model R²**: 0.855 (Linear Regression on annual temperature)
- **Anomalies**: Multiple El Niño-style hot anomaly clusters detected

---

## 🔮 Forecasting

Two models implemented:

1. **Linear Regression** — Fast, interpretable trend line on annual averages
2. **ARIMA(1,1,1)(1,1,1)₁₂** — Seasonal monthly forecast with 95% confidence intervals

---

## 🚀 Future Improvements

- [ ] Region-wise climate comparison (city/country level)
- [ ] Live weather API integration (OpenWeatherMap)
- [ ] Geospatial map with choropleth climate overlays
- [ ] LSTM neural network for deep time-series forecasting
- [ ] CO₂-to-temperature impact scoring model
- [ ] PDF auto-report generation
- [ ] Satellite data integration (NASA Earth Engine)

---

## 🎤 Interview Preparation

<details>
<summary><b>Q1: Explain your Climate Trend Analyzer project.</b></summary>

I built a data science system that analyzes 60 years of monthly climate data — temperature, CO₂, rainfall, and sea level — to identify long-term warming trends and climate anomalies. The pipeline includes data generation, preprocessing, statistical analysis, ML forecasting, and a dynamic Streamlit dashboard with 6 interactive analysis tabs.
</details>

<details>
<summary><b>Q2: How did you detect climate anomalies?</b></summary>

I used Z-score statistical thresholding. For each data point, I computed how many standard deviations it sits from the historical mean. Points beyond ±2σ (configurable in the dashboard) are flagged as anomalies — this correctly identifies El Niño-style heat events and unusual cold periods.
</details>

<details>
<summary><b>Q3: Why did you use ARIMA for forecasting?</b></summary>

Climate data is classic time-series data with trend and strong seasonal cycles. ARIMA(1,1,1)(1,1,1)₁₂ handles both: the (1,1,1) handles non-stationarity and autocorrelation, and the seasonal (1,1,1)₁₂ captures the 12-month periodicity. This makes it far more appropriate than simple regression for short-term monthly forecasting.
</details>

---

## 📝 Resume Bullet Points

- Built a **Climate Trend Analyzer** using Python, Streamlit, and Plotly; processed 720 monthly climate records to detect warming trends (+0.023°C/year) and anomaly events via Z-score thresholding
- Implemented **ARIMA(1,1,1)(1,1,1)₁₂** and Linear Regression models (R²=0.855) to forecast temperature trajectories 10+ years ahead with 95% confidence intervals
- Designed a **6-tab interactive dark-themed dashboard** with sidebar controls for dynamic year-range filtering, variable selection, and real-time anomaly threshold tuning

---

## 👤 Author

**[Your Name]**  
Data Science Portfolio Project | [LinkedIn](https://linkedin.com) | [GitHub](https://github.com)

---

<div align="center">
⭐ Star this repo if you found it helpful!
</div>
