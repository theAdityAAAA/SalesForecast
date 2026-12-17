"""Edge cases of the Streamlit app's predictor (no trained model or MLflow needed)"""

import importlib.util
import os

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location(
    "simple_predictor", os.path.join(ROOT, "include", "forecasting", "predictor.py")
)
simple_predictor = importlib.util.module_from_spec(spec)
spec.loader.exec_module(simple_predictor)


class FakeLoader:
    """Stands in for the trained models: predicts yesterday's sales plus 10"""

    loaded = True
    scalers = None
    encoders = None
    feature_cols = ["dayofweek", "sales_lag_1", "sales_lag_7", "sales_rolling_7_mean", "sales_rolling_3_std"]

    def predict(self, X, model_type="ensemble"):
        return X["sales_lag_1"].to_numpy() + 10


def predict(data, **kwargs):
    return simple_predictor.SimplePredictor(FakeLoader()).predict(pd.DataFrame(data), **kwargs)


def history(days=10, **extra):
    return {"date": pd.date_range("2021-03-01", periods=days), "sales": 100.0, **extra}


def test_each_day_builds_on_the_previous_forecast():
    result = predict(history(), forecast_days=3)
    assert result["success"] and result["warnings"] == []
    assert result["predictions"]["predicted_sales"].tolist() == [110, 120, 130]
    assert result["predictions"]["date"].iloc[0] == pd.Timestamp("2021-03-11")
    assert result["summary"]["forecast_days"] == 3


@pytest.mark.parametrize("data, message", [
    ({"date": ["2021-03-01"]}, "sales"),
    ({"date": ["not a date"], "sales": [5]}, "No usable rows"),
    ({"date": [], "sales": []}, "No usable rows"),
])
def test_unusable_data_gives_a_clear_error(data, message):
    result = predict(data)
    assert not result["success"] and message in result["error"]


def test_bad_rows_are_skipped_and_reported():
    data = {"date": ["2021-03-01", "2021-03-02", "oops", "2021-03-03"], "sales": ["$1,000", "900", "5", "n/a"]}
    result = predict(data, forecast_days=1)
    assert result["history"]["sales"].tolist() == [1000, 900]
    assert any("Skipped 2 row(s)" in w for w in result["warnings"])


def test_negative_sales_become_zero():
    result = predict({"date": ["2021-03-01", "2021-03-02"], "sales": [50, -20]}, forecast_days=1)
    assert result["history"]["sales"].tolist() == [50, 0]
    assert any("negative" in w for w in result["warnings"])


def test_missing_days_are_filled():
    result = predict({"date": ["2021-03-04", "2021-03-01"], "sales": [400, 100]}, forecast_days=1)
    assert result["history"]["sales"].tolist() == [100, 200, 300, 400]
    assert any("Filled 2 missing day(s)" in w for w in result["warnings"])


def test_only_the_most_recent_store_is_used():
    data = {"date": ["2021-03-02", "2021-03-01", "2021-03-01"], "store_id": ["b", "a", "b"], "sales": [7, 99, 5]}
    result = predict(data, forecast_days=1)
    assert result["store_id"] == "b" and result["history"]["sales"].tolist() == [5, 7]
    assert any("2 stores" in w for w in result["warnings"])


def test_compact_dates_and_several_rows_per_day():
    result = predict({"date": [20210301, 20210301, 20210302], "sales": [10, 20, 5]}, forecast_days=1)
    assert result["history"]["date"].iloc[0] == pd.Timestamp("2021-03-01")
    assert result["history"]["sales"].tolist() == [30, 5]


def test_short_history_warns_and_never_forecasts_nan_or_negative():
    result = predict({"date": ["2021-03-01"], "sales": [1]}, forecast_days=5)
    values = result["predictions"]["predicted_sales"]
    assert np.isfinite(values).all() and (values >= 0).all()
    assert any("days of history" in w for w in result["warnings"])


@pytest.mark.parametrize("dates, first", [
    (["30/03/2021", "31/03/2021", "01/04/2021"], "2021-03-30"),  # day first, clear from the 30
    (["03/30/2021", "03/31/2021", "04/01/2021"], "2021-03-30"),  # month first, clear from the 30
    (["01/04/2021", "02/04/2021", "03/04/2021"], "2021-04-01"),  # unclear: consecutive days win
    (["2021-03-30", "2021-03-31", "2021-04-01"], "2021-03-30"),
])
def test_day_first_and_month_first_dates(dates, first):
    result = predict({"date": dates, "sales": [1, 2, 3]}, forecast_days=1)
    assert result["history"]["date"].iloc[0] == pd.Timestamp(first)
    assert len(result["history"]) == 3


def test_a_chosen_store_is_used():
    data = {"date": ["2021-03-02", "2021-03-01", "2021-03-01"], "store_id": ["b", "a", "b"], "sales": [7, 99, 5]}
    assert predict(data, forecast_days=1, store_id="a")["history"]["sales"].tolist() == [99]


@pytest.mark.parametrize("days", [0, -5, 5000])
def test_forecast_length_is_limited(days):
    assert "between 1 and 90" in predict(history(), forecast_days=days)["error"]


def test_all_zero_sales_give_a_clear_error():
    assert "nothing to forecast" in predict({"date": ["2021-03-01"], "sales": [0]})["error"]


def test_internal_errors_are_not_shown_to_the_visitor():
    class Broken(FakeLoader):
        def predict(self, X, model_type="ensemble"):
            raise RuntimeError("secret path /usr/local")

    result = simple_predictor.SimplePredictor(Broken()).predict(pd.DataFrame(history()))
    assert not result["success"] and "secret" not in result["error"]


@pytest.mark.parametrize("level", [500, 50_000, 5_000_000])
def test_shops_of_any_size_get_a_forecast_at_their_own_level(level):
    class Scaler:
        mean_, scale_ = np.array([40_000.0, 40_000.0]), np.array([10_000.0, 10_000.0])

        def transform(self, X):
            return X.to_numpy()

    class TreeLike(FakeLoader):  # like a tree model, can't go outside the training range
        feature_cols = ["sales_lag_1", "sales_rolling_30_mean"]
        scalers = {"standard": Scaler()}

        def predict(self, X, model_type="ensemble"):
            return X["sales_lag_1"].clip(20_000, 60_000).to_numpy()

    data = pd.DataFrame({"date": pd.date_range("2021-03-01", periods=40), "sales": float(level)})
    result = simple_predictor.SimplePredictor(TreeLike()).predict(data, forecast_days=3)
    assert result["predictions"]["predicted_sales"].tolist() == pytest.approx([level] * 3)
