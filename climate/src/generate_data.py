"""
generate_data.py
----------------
Generates a realistic synthetic climate dataset for the Climate Trend Analyzer.
Simulates 60 years (1964–2023) of monthly climate data with:
  - Long-term warming trend
  - Seasonal cycles
  - Random noise
  - Injected climate anomalies
  - CO₂ rise curve
  - Sea level rise
  - Rainfall variability
"""

import pandas as pd
import numpy as np

def generate_climate_data(
    start_year: int = 1964,
    end_year: int = 2023,
    seed: int = 42
) -> pd.DataFrame:
    np.random.seed(seed)

    dates = pd.date_range(start=f"{start_year}-01-01", end=f"{end_year}-12-31", freq="MS")
    n = len(dates)
    t = np.arange(n)

    # --- Temperature (°C) ---
    # Base: 14°C in 1964, warming +1.4°C over 60 years
    baseline_temp     = 14.0
    warming_trend     = 0.023 * (t / 12)           # ~1.4°C per 60 years
    seasonal_temp     = 6.5 * np.sin(2 * np.pi * t / 12 - np.pi / 2)
    noise_temp        = np.random.normal(0, 0.4, n)
    # Inject El Niño anomalies (every ~7 years, strong positive spike)
    anomaly_temp      = np.zeros(n)
    for spike_month in [84, 168, 252, 360, 444, 528]:
        if spike_month < n:
            anomaly_temp[spike_month:spike_month+6] += np.linspace(1.8, 0, 6)
    temperature = baseline_temp + warming_trend + seasonal_temp + noise_temp + anomaly_temp

    # --- CO₂ (ppm) ---
    co2_base    = 318.0  # 1964 Mauna Loa value
    co2_trend   = 1.7 * (t / 12)  # ~1.7 ppm/year early, now ~2.5
    co2_accel   = 0.012 * (t / 12) ** 2
    co2_seasonal= 3.5 * np.sin(2 * np.pi * t / 12)
    co2_noise   = np.random.normal(0, 0.3, n)
    co2         = co2_base + co2_trend + co2_accel + co2_seasonal + co2_noise

    # --- Rainfall (mm/month) ---
    rainfall_base    = 75.0
    rainfall_seasonal= 25 * np.sin(2 * np.pi * t / 12 + np.pi / 4)
    rainfall_trend   = -0.05 * (t / 12)  # slight drying trend
    rainfall_noise   = np.random.normal(0, 12, n)
    # Drought events
    drought = np.zeros(n)
    for d in [120, 300, 480]:
        if d < n:
            drought[d:d+12] -= 20
    rainfall = np.clip(rainfall_base + rainfall_seasonal + rainfall_trend + rainfall_noise + drought, 0, None)

    # --- Humidity (%) ---
    humidity = np.clip(
        65 + 10 * np.sin(2 * np.pi * t / 12 + 0.5) + np.random.normal(0, 3, n),
        20, 100
    )

    # --- Sea Level Rise (mm, relative to 1964 baseline) ---
    sea_level = 0.5 * (t / 12) + 0.008 * (t / 12) ** 2 + np.random.normal(0, 1.5, n)

    # --- Extreme Heat Days per month (count) ---
    extreme_heat = np.clip(
        (warming_trend * 3) + 2 * np.clip(np.sin(2 * np.pi * t / 12), 0, 1) + np.random.poisson(1.5, n),
        0, 31
    ).astype(int)

    df = pd.DataFrame({
        "Date":          dates,
        "Year":          dates.year,
        "Month":         dates.month,
        "Month_Name":    dates.strftime("%b"),
        "Temperature":   np.round(temperature, 3),
        "CO2_ppm":       np.round(co2, 2),
        "Rainfall_mm":   np.round(rainfall, 2),
        "Humidity_pct":  np.round(humidity, 1),
        "Sea_Level_mm":  np.round(sea_level, 2),
        "Extreme_Heat_Days": extreme_heat,
    })

    # Flag anomalies: temperature > mean + 2*std
    mean_t = df["Temperature"].mean()
    std_t  = df["Temperature"].std()
    df["Temp_Anomaly"] = np.round(df["Temperature"] - mean_t, 3)
    df["Is_Anomaly"]   = (np.abs(df["Temp_Anomaly"]) > 2 * std_t).astype(int)

    return df


if __name__ == "__main__":
    df = generate_climate_data()
    df.to_csv("../data/climate_data.csv", index=False)
    print(f"✅ Dataset generated: {len(df)} rows, {len(df.columns)} columns")
    print(df.head())
