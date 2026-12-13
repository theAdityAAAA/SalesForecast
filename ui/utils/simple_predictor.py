"""
Simple predictor for sales forecasting.

Forecasts are made recursively, one day at a time: each predicted day is appended to the
sales history, so the lag/rolling features of the next day are built from it. This matches
how the models were trained (features only ever use days *before* the predicted day) and
avoids the flat forecasts you get when every future day reuses the same lag values.
"""

import re
import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    import holidays
    _US_HOLIDAYS = holidays.US()
except Exception:  # holidays is optional; without it no day is flagged as a holiday
    _US_HOLIDAYS = None

logger = logging.getLogger(__name__)

_LAG_RE = re.compile(r"^sales_lag_(\d+)$")
_ROLLING_RE = re.compile(r"^sales_rolling_(\d+)_(mean|std|min|max|median)$")


class SimplePredictor:
    """Simple predictor that works with SimpleModelLoader"""

    def __init__(self, model_loader):
        self.model_loader = model_loader

    # ------------------------------------------------------------------ helpers
    def _scaler(self):
        scalers = self.model_loader.scalers or {}
        # Training stores the fitted StandardScaler under 'standard'
        return scalers.get("standard") or scalers.get("features")

    def _training_means(self, feature_cols: List[str]) -> Dict[str, float]:
        """Average value of every feature in the training data (from the fitted scaler).

        Used for inputs the user can't provide, e.g. customer traffic or promotions,
        so the model sees a typical value instead of an arbitrary constant.
        """
        scaler = self._scaler()
        if scaler is None or not hasattr(scaler, "mean_"):
            return {}
        names = list(getattr(scaler, "feature_names_in_", feature_cols))
        return {name: float(mean) for name, mean in zip(names, scaler.mean_)}

    @staticmethod
    def _clean_history(input_data: pd.DataFrame) -> Tuple[pd.DataFrame, Optional[str]]:
        """One row per date for a single store, sorted by date."""
        df = input_data.copy()
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()
        df["sales"] = pd.to_numeric(df["sales"], errors="coerce")

        store_id = None
        if "store_id" in df.columns and df["store_id"].notna().any():
            # If the file holds several stores, forecast the store of the most recent row
            store_id = str(df.sort_values("date")["store_id"].dropna().iloc[-1])
            df = df[df["store_id"].astype(str) == store_id]

        agg = {"sales": "sum"}
        for col in ("customer_traffic", "has_promotion"):
            if col in df.columns:
                agg[col] = "mean"
        daily = df.groupby("date").agg(agg).dropna(subset=["sales"]).sort_index()
        return daily, store_id

    @staticmethod
    def _date_features(date: pd.Timestamp) -> Dict[str, float]:
        """Same calendar features as include/feature_engineering/feature_pipeline.py"""
        return {
            "year": date.year,
            "month": date.month,
            "day": date.day,
            "dayofweek": date.dayofweek,
            "quarter": date.quarter,
            "weekofyear": date.isocalendar()[1],
            "is_weekend": int(date.dayofweek >= 5),
            "is_holiday": int(_US_HOLIDAYS is not None and date in _US_HOLIDAYS),
            "month_sin": np.sin(2 * np.pi * date.month / 12),
            "month_cos": np.cos(2 * np.pi * date.month / 12),
            "day_sin": np.sin(2 * np.pi * date.day / 31),
            "day_cos": np.cos(2 * np.pi * date.day / 31),
            "dayofweek_sin": np.sin(2 * np.pi * date.dayofweek / 7),
            "dayofweek_cos": np.cos(2 * np.pi * date.dayofweek / 7),
        }

    @staticmethod
    def _history_features(history: List[float], feature_cols: List[str]) -> Dict[str, float]:
        """Lag and rolling features computed from the days before the predicted day."""
        feats = {}
        fallback = float(np.mean(history))
        for col in feature_cols:
            lag_match = _LAG_RE.match(col)
            if lag_match:
                lag = int(lag_match.group(1))
                feats[col] = history[-lag] if len(history) >= lag else fallback
                continue
            roll_match = _ROLLING_RE.match(col)
            if roll_match:
                window = np.asarray(history[-int(roll_match.group(1)):], dtype=float)
                func = roll_match.group(2)
                if func == "std":
                    # pandas rolling std uses ddof=1 (training); a single value has no spread
                    feats[col] = float(np.std(window, ddof=1)) if len(window) > 1 else 0.0
                else:
                    feats[col] = float(getattr(np, func)(window))
        return feats

    def _encode_store(self, store_id: Optional[str], warnings: List[str]) -> Optional[float]:
        encoders = self.model_loader.encoders or {}
        encoder = encoders.get("store_id")
        if encoder is None:
            return None
        known = [str(s) for s in encoder.classes_]
        if store_id not in known:
            warnings.append(
                f"Store '{store_id}' was not in the training data; using '{known[0]}' as its profile."
            )
            store_id = known[0]
        return float(encoder.transform([store_id])[0])

    # ------------------------------------------------------------------ public API
    def predict(self, input_data: pd.DataFrame, model_type: str = "ensemble",
                forecast_days: int = 30) -> Dict[str, Any]:
        """Forecast the next `forecast_days` days of sales from the historical input."""
        try:
            if not self.model_loader.loaded:
                return {"success": False, "error": "Models not loaded"}

            feature_cols = self.model_loader.feature_cols
            if not feature_cols:
                return {
                    "success": False,
                    "error": "The training run has no feature_cols.pkl. Re-run the training DAG.",
                }

            daily, store_id = self._clean_history(input_data)
            if daily.empty:
                return {"success": False, "error": "No valid (date, sales) rows in the input data."}

            warnings: List[str] = []
            max_lookback = max(
                [int(m.group(1)) for c in feature_cols for m in [_LAG_RE.match(c) or _ROLLING_RE.match(c)] if m]
                or [1]
            )
            if len(daily) < max_lookback:
                warnings.append(
                    f"Only {len(daily)} days of history given; the model uses up to {max_lookback} days. "
                    "Missing history is filled with the average, so the forecast is less reliable."
                )

            means = self._training_means(feature_cols)
            store_code = self._encode_store(store_id or "store_001", warnings)

            # Exogenous inputs: use the user's recent values if supplied, else the training average
            exog = {}
            for col in ("customer_traffic", "has_promotion"):
                if col in feature_cols:
                    if col in daily.columns and daily[col].notna().any():
                        exog[col] = float(daily[col].tail(28).mean())
                    else:
                        exog[col] = means.get(col, 0.0)

            scaler = self._scaler()
            history = daily["sales"].astype(float).tolist()
            last_date = daily.index.max()
            future_dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=forecast_days, freq="D")

            predictions = []
            for date in future_dates:
                row = {**self._date_features(date), **self._history_features(history, feature_cols), **exog}
                if store_code is not None:
                    row["store_id"] = store_code
                # Anything still missing (e.g. a feature added to training later): training average
                X = pd.DataFrame([{c: row.get(c, means.get(c, 0.0)) for c in feature_cols}]).astype(float)
                if scaler is not None:
                    X = pd.DataFrame(scaler.transform(X), columns=feature_cols)
                pred = float(np.asarray(self.model_loader.predict(X, model_type=model_type)).ravel()[0])
                pred = max(pred, 0.0)  # sales can't be negative
                predictions.append(pred)
                history.append(pred)  # recursive: tomorrow's lags/rolling stats include today's forecast

            predictions = np.asarray(predictions)
            results_df = pd.DataFrame({
                "date": future_dates,
                "predicted_sales": predictions,
                # Simple +/-10% band around the forecast (not a statistical confidence interval)
                "lower_bound": predictions * 0.9,
                "upper_bound": predictions * 1.1,
            })

            summary = {
                "total_predicted_sales": float(predictions.sum()),
                "average_daily_sales": float(predictions.mean()),
                "max_daily_sales": float(predictions.max()),
                "min_daily_sales": float(predictions.min()),
            }

            return {
                "success": True,
                "predictions": results_df,
                "summary": summary,
                "model_type": model_type,
                "store_id": store_id,
                "warnings": warnings,
            }

        except Exception as e:
            logger.error(f"Prediction error: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return {"success": False, "error": str(e)}
