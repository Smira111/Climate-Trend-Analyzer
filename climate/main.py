"""
main.py
-------
Generates the dataset and runs basic analysis.
For the full dashboard: streamlit run app/app.py
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from generate_data import generate_climate_data
from preprocess   import engineer_features, get_annual_summary, detect_anomalies
from forecast     import linear_forecast

def main():
    print("=" * 60)
    print("  CLIMATE TREND ANALYZER")
    print("=" * 60)

    print("\n[1/4] Generating synthetic climate dataset...")
    df = generate_climate_data(1964, 2023)
    os.makedirs("data", exist_ok=True)
    df.to_csv("data/climate_data.csv", index=False)
    print(f"  ✅ Saved: data/climate_data.csv  ({len(df)} rows)")

    print("\n[2/4] Engineering features...")
    df = engineer_features(df)
    annual = get_annual_summary(df)
    annual.to_csv("data/annual_summary.csv", index=False)
    print(f"  ✅ Saved: data/annual_summary.csv")

    print("\n[3/4] Detecting anomalies...")
    anomalies = detect_anomalies(df, z_threshold=2.0)
    os.makedirs("outputs", exist_ok=True)
    anomalies.to_csv("outputs/anomalies.csv", index=False)
    print(f"  ✅ Found {len(anomalies)} anomalies → outputs/anomalies.csv")

    print("\n[4/4] Forecasting temperature (linear regression)...")
    fc, model = linear_forecast(annual, years_ahead=10)
    print(f"  ✅ Warming rate: +{model.coef_[0]:.4f}°C/year")
    print(f"  ✅ R² score:      {model.score(annual[['Year']], annual['Avg_Temp']):.4f}")

    print("\n" + "=" * 60)
    print("  Dataset Summary")
    print("=" * 60)
    print(df[["Temperature","CO2_ppm","Rainfall_mm","Sea_Level_mm"]].describe().round(2))

    print("\n✅ All done! Launch the dashboard with:")
    print("   streamlit run app/app.py\n")

if __name__ == "__main__":
    main()
