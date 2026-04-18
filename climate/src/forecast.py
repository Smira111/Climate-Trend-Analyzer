"""
forecast.py
-----------
Temperature forecasting using Linear Regression and ARIMA (if available).
Returns forecast DataFrames ready for plotting.
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression


def linear_forecast(annual_df: pd.DataFrame, years_ahead: int = 10) -> pd.DataFrame:
    """
    Simple linear regression on annual average temperature.
    Returns a DataFrame with historical + forecast values.
    """
    X = annual_df[["Year"]].values
    y = annual_df["Avg_Temp"].values

    model = LinearRegression()
    model.fit(X, y)

    future_years = np.arange(annual_df["Year"].max() + 1,
                             annual_df["Year"].max() + years_ahead + 1)
    future_X = future_years.reshape(-1, 1)
    future_y = model.predict(future_X)

    hist_df = pd.DataFrame({
        "Year":       annual_df["Year"].values,
        "Temp":       y,
        "Predicted":  model.predict(X),
        "Type":       "Historical"
    })
    fut_df = pd.DataFrame({
        "Year":       future_years,
        "Temp":       np.nan,
        "Predicted":  future_y,
        "Type":       "Forecast"
    })

    result = pd.concat([hist_df, fut_df], ignore_index=True)
    result["R2"] = model.score(X, y)
    result["Slope"] = model.coef_[0]
    return result, model


def arima_forecast(monthly_df: pd.DataFrame, periods: int = 36):
    """
    ARIMA-based temperature forecast.
    Returns (forecast_series, conf_int_df) or None if statsmodels unavailable.
    """
    try:
        from statsmodels.tsa.arima.model import ARIMA

        ts = monthly_df.set_index("Date")["Temperature"].asfreq("MS")
        model = ARIMA(ts, order=(1, 1, 1), seasonal_order=(1, 1, 1, 12))
        fit   = model.fit()
        fc    = fit.get_forecast(steps=periods)
        fc_df = fc.summary_frame(alpha=0.05)
        fc_df.index.name = "Date"
        fc_df = fc_df.reset_index()
        fc_df.columns = ["Date", "Forecast", "SE", "Lower_CI", "Upper_CI"]
        return fc_df

    except Exception:
        return None
