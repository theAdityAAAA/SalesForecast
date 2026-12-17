"""How good are the forecasts people actually get from the app?

The usual test score predicts one day ahead and knows the real sales of the day before. The
app predicts up to 90 days ahead from its own forecasts, which is harder. So: stand at
several past dates, forecast the next 30 days with the app's own code, compare with what
really happened.
"""

from types import SimpleNamespace
from typing import Dict

import numpy as np
import pandas as pd

from forecasting.predictor import SimplePredictor


def backtest(trainer, data: pd.DataFrame, first_date: pd.Timestamp, horizon: int = 30) -> Dict[str, float]:
    """`data` has date, store_id and sales; nothing after `first_date` was used in training."""
    loader = SimpleNamespace(
        loaded=True, feature_cols=trainer.feature_cols, scalers=trainer.scalers, encoders=trainer.encoders,
        predict=lambda X, model_type: trainer.models[model_type].predict(X),
    )
    predictor = SimplePredictor(loader)
    rows = []
    for start in pd.date_range(first_date, data["date"].max() - pd.Timedelta(days=horizon - 1), freq=f"{horizon}D"):
        for _, store in data.groupby("store_id"):
            past = store[store["date"] < start].sort_values("date").tail(90)
            result = predictor.predict(past[["date", "sales"]], forecast_days=horizon)
            if not result["success"]:
                raise RuntimeError(f"Backtest forecast failed: {result['error']}")
            actual = result["predictions"].merge(store[["date", "sales"]], on="date")
            actual["average"] = past["sales"].tail(28).mean()  # the simple guess to beat
            rows.append(actual[actual["sales"] > 0])
    if not rows:
        return {}
    df = pd.concat(rows)
    error = (df["predicted_sales"] - df["sales"]).abs() / df["sales"] * 100
    return {
        "backtest_30d_mape": float(error.mean()),
        "backtest_30d_error_p80": float(np.quantile(error, 0.8)),
        "backtest_30d_mape_simple_average": float(((df["average"] - df["sales"]).abs() / df["sales"]).mean() * 100),
    }
