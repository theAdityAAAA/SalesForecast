"""
Simple predictor for sales forecasting, used by the Streamlit app and by the training
pipeline's backtest, so the reported error is measured with the code the app really runs.

Forecasts are made recursively, one day at a time: each predicted day is appended to the
sales history, so the lag/rolling features of the next day are built from it. This matches
how the models were trained (features only ever use days *before* the predicted day) and
avoids the flat forecasts you get when every future day reuses the same lag values.

Tree models can't predict values outside the range they were trained on. So for a shop much
smaller or bigger than the training stores, sales are rescaled into that range first and the
forecast is scaled back at the end.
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

MAX_FORECAST_DAYS = 90
DEFAULT_ERROR_RANGE = 0.20  # used when the training run has no backtest result

_LAG_RE = re.compile(r"^sales_lag_(\d+)$")
_SLASH_DATE_RE = re.compile(r"^\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}")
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

    def _scale_to_training_size(self, level: float, feature_cols: List[str]) -> float:
        """Factor that brings a store's average sales into the training range (1 if it is in it)"""
        scaler, column = self._scaler(), "sales_rolling_30_mean"
        if scaler is None or column not in feature_cols:
            return 1.0
        i = feature_cols.index(column)
        mean, spread = float(scaler.mean_[i]), float(scaler.scale_[i])
        low, high = max(mean - 1.5 * spread, 0.25 * mean), mean + 1.5 * spread
        return min(max(level, low), high) / level

    @staticmethod
    def _parse_dates(dates: pd.Series, warnings: List[str]) -> pd.Series:
        if pd.api.types.is_numeric_dtype(dates):
            dates = dates.astype("Int64").astype(str)  # 20210315 is a date, not a timestamp

        def parse(**kwargs):
            return pd.to_datetime(dates, errors="coerce", utc=True, **kwargs).dt.tz_localize(None).dt.normalize()

        text = dates.dropna().astype(str).str.strip()
        if not text.empty and _SLASH_DATE_RE.match(text.iloc[0]):
            # 03/04/2021 is 3 April or March 4. Daily data has no big jumps, so the right reading
            # is the one that loses no rows and covers the shortest period.
            month_first, day_first = parse(format="mixed"), parse(format="mixed", dayfirst=True)
            strict = text.str.extract(r"^(\d{1,2})[/.-](\d{1,2})").astype(float)
            if (strict[1] > 12).any():
                return month_first
            if (strict[0] > 12).any() or (day_first.max() - day_first.min()) < (month_first.max() - month_first.min()):
                warnings.append("Read the dates as day/month/year.")
                return day_first
            return month_first
        return parse()

    @staticmethod
    def _clean_history(input_data: pd.DataFrame, warnings: List[str], store_id: Optional[str] = None) -> Tuple[pd.DataFrame, Optional[str]]:
        """One row per calendar day for a single store, sorted by date.

        Problems that can be repaired are repaired and reported in `warnings`.
        """
        missing = [c for c in ("date", "sales") if c not in input_data.columns]
        if missing:
            raise ValueError(f"The data needs the column(s): {', '.join(missing)}")

        df = input_data.copy()
        df["date"] = SimplePredictor._parse_dates(df["date"], warnings)
        if not pd.api.types.is_numeric_dtype(df["sales"]):
            df["sales"] = df["sales"].astype(str).str.replace(r"[$,\s]", "", regex=True)  # "$25,000" -> 25000
        df["sales"] = pd.to_numeric(df["sales"], errors="coerce").replace([np.inf, -np.inf], np.nan)

        bad = df["date"].isna() | df["sales"].isna()
        if bad.any():
            warnings.append(f"Skipped {int(bad.sum())} row(s) with an unreadable date or sales value.")
            df = df[~bad].copy()
        if df.empty:
            raise ValueError("No usable rows: every row has an unreadable date or sales value.")
        negative = df["sales"] < 0
        if negative.any():
            warnings.append(f"Treated {int(negative.sum())} negative sales value(s) as 0.")
            df["sales"] = df["sales"].clip(lower=0)

        if "store_id" in df.columns and df["store_id"].notna().any():
            df["store_id"] = df["store_id"].astype(str).str.strip()
            stores = df.sort_values("date", kind="stable")["store_id"]
            if store_id is None:
                # If the file holds several stores, forecast the store of the most recent row
                store_id = stores.iloc[-1]
                if stores.nunique() > 1:
                    warnings.append(f"The data has {stores.nunique()} stores; forecasting only '{store_id}'.")
            df = df[df["store_id"] == store_id]
            if df.empty:
                raise ValueError(f"No usable rows for store '{store_id}'.")

        agg = {"sales": "sum"}
        if "has_promotion" in df.columns:
            df["has_promotion"] = pd.to_numeric(df["has_promotion"], errors="coerce")
            agg["has_promotion"] = "mean"
        daily = df.groupby("date").agg(agg).sort_index()

        # "7 days ago" is counted in rows, so every calendar day needs a row
        gaps = (daily.index[-1] - daily.index[0]).days + 1 - len(daily)
        if gaps > 0:
            warnings.append(f"Filled {gaps} missing day(s) using the days around them.")
            daily = daily.asfreq("D").interpolate()
            daily.index.name = "date"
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

    # ------------------------------------------------------------------ public API
    def predict(self, input_data: pd.DataFrame, model_type: str = "ensemble",
                forecast_days: int = 30, store_id: Optional[str] = None) -> Dict[str, Any]:
        """Forecast the next `forecast_days` days of sales from the historical input.

        `store_id` picks the store when the data holds several.
        """
        try:
            if not self.model_loader.loaded:
                return {"success": False, "error": "Models not loaded"}

            feature_cols = self.model_loader.feature_cols
            if not feature_cols:
                return {
                    "success": False,
                    "error": "The training run has no feature_cols.pkl. Re-run the training DAG.",
                }

            if not 1 <= forecast_days <= MAX_FORECAST_DAYS:
                raise ValueError(f"Choose between 1 and {MAX_FORECAST_DAYS} days.")

            warnings: List[str] = []
            daily, store_id = self._clean_history(input_data, warnings, store_id)
            if daily["sales"].tail(30).sum() == 0:
                raise ValueError("Sales are 0 for the whole recent period, so there is nothing to forecast from.")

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

            # Promotions: the store's recent level if supplied, else the training average
            exog = {}
            if "has_promotion" in feature_cols:
                recent = daily["has_promotion"].tail(28) if "has_promotion" in daily.columns else pd.Series(dtype=float)
                exog["has_promotion"] = float(recent.mean()) if recent.notna().any() else means.get("has_promotion", 0.0)

            scaler = self._scaler()
            scale = self._scale_to_training_size(float(daily["sales"].tail(30).mean()), feature_cols)
            history = (daily["sales"].astype(float) * scale).tolist()
            last_date = daily.index.max()
            future_dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=forecast_days, freq="D")

            predictions = []
            for date in future_dates:
                row = {**self._date_features(date), **self._history_features(history, feature_cols), **exog}
                # Anything still missing (e.g. a feature added to training later): training average
                X = pd.DataFrame([{c: row.get(c, means.get(c, 0.0)) for c in feature_cols}]).astype(float)
                if scaler is not None:
                    X = pd.DataFrame(scaler.transform(X), columns=feature_cols)
                pred = float(np.asarray(self.model_loader.predict(X, model_type=model_type)).ravel()[0])
                pred = max(pred, 0.0)  # sales can't be negative
                predictions.append(pred)
                history.append(pred)  # recursive: tomorrow's lags/rolling stats include today's forecast

            predictions = np.asarray(predictions) / scale
            error = (getattr(self.model_loader, "metrics", None) or {}).get("backtest_30d_error_p80")
            error = error / 100 if error else DEFAULT_ERROR_RANGE
            results_df = pd.DataFrame({
                "date": future_dates,
                "predicted_sales": predictions,
                # 8 out of 10 days in the backtest were within this distance of the forecast
                "lower_bound": predictions * max(1 - error, 0),
                "upper_bound": predictions * (1 + error),
            })

            summary = {
                "total_predicted_sales": float(predictions.sum()),
                "average_daily_sales": float(predictions.mean()),
                "max_daily_sales": float(predictions.max()),
                "min_daily_sales": float(predictions.min()),
                "forecast_days": len(predictions),
            }

            return {
                "success": True,
                "predictions": results_df,
                "history": daily["sales"].reset_index(),  # cleaned input, for the chart
                "summary": summary,
                "model_type": model_type,
                "store_id": store_id,
                "error_range": error,
                "warnings": warnings,
            }

        except ValueError as e:  # a problem with the data, worded for the user above
            logger.warning(f"Cannot forecast: {e}")
            return {"success": False, "error": str(e)}

        except Exception:  # details go to the log, not to the visitor
            logger.exception("Prediction error")
            return {"success": False, "error": "Something went wrong while making the forecast. See the app log."}
