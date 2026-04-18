"""
preprocess.py
-------------
Handles all data cleaning and feature engineering for the Climate Trend Analyzer.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler


def load_and_clean(filepath: str) -> pd.DataFrame:
    """Load CSV, parse dates, sort, handle missing values."""
    df = pd.read_csv(filepath, parse_dates=["Date"])
    df = df.sort_values("Date").reset_index(drop=True)

    # Fill any missing numeric values with column mean
    num_cols = df.select_dtypes(include=np.number).columns
    for col in num_cols:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].mean())

    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add rolling averages, decade column, seasonal labels."""
    df = df.copy()

    # 12-month rolling average for temperature and CO2
    df["Temp_Rolling12"]  = df["Temperature"].rolling(12, min_periods=1).mean()
    df["CO2_Rolling12"]   = df["CO2_ppm"].rolling(12, min_periods=1).mean()
    df["Rain_Rolling12"]  = df["Rainfall_mm"].rolling(12, min_periods=1).mean()

    # Decade label
    df["Decade"] = (df["Year"] // 10 * 10).astype(str) + "s"

    # Season label
    season_map = {12: "Winter", 1: "Winter", 2: "Winter",
                   3: "Spring",  4: "Spring",  5: "Spring",
                   6: "Summer",  7: "Summer",  8: "Summer",
                   9: "Autumn", 10: "Autumn", 11: "Autumn"}
    df["Season"] = df["Month"].map(season_map)

    # Year-over-year temperature change
    annual = df.groupby("Year")["Temperature"].mean().rename("Annual_Temp")
    df = df.merge(annual, on="Year", how="left")
    df["YoY_Temp_Change"] = df.groupby("Month")["Temperature"].diff()

    return df


def get_annual_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate monthly data into annual statistics."""
    agg = df.groupby("Year").agg(
        Avg_Temp       = ("Temperature",      "mean"),
        Max_Temp       = ("Temperature",      "max"),
        Min_Temp       = ("Temperature",      "min"),
        Total_Rainfall = ("Rainfall_mm",      "sum"),
        Avg_CO2        = ("CO2_ppm",          "mean"),
        Avg_Humidity   = ("Humidity_pct",     "mean"),
        Sea_Level_End  = ("Sea_Level_mm",     "last"),
        Anomaly_Count  = ("Is_Anomaly",       "sum"),
        Extreme_Days   = ("Extreme_Heat_Days","sum"),
    ).reset_index()
    agg["Avg_Temp"]       = agg["Avg_Temp"].round(3)
    agg["Avg_CO2"]        = agg["Avg_CO2"].round(2)
    agg["Total_Rainfall"] = agg["Total_Rainfall"].round(1)
    return agg


def detect_anomalies(df: pd.DataFrame, z_threshold: float = 2.0) -> pd.DataFrame:
    """Return subset of rows where temperature is anomalous."""
    mean = df["Temperature"].mean()
    std  = df["Temperature"].std()
    anomalies = df[np.abs(df["Temperature"] - mean) > z_threshold * std].copy()
    anomalies["Z_Score"] = ((anomalies["Temperature"] - mean) / std).round(2)
    return anomalies
