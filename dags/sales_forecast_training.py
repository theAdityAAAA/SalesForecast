from datetime import datetime, timedelta
from airflow.decorators import dag, task
from airflow.exceptions import AirflowFailException
from airflow.operators.bash import BashOperator
import pandas as pd
import os
import sys

# Add include path
sys.path.append("/usr/local/airflow/include")

from ml_models.train_models import ModelTrainer
from utils.mlflow_utils import MLflowManager
from data_validation.validators import DataValidator


default_args = {
    "owner": "data-team",
    "depends_on_past": False,
    "start_date": datetime(2025, 7, 22),
    # No SMTP server is configured locally, so failure emails would only add errors
    "email_on_failure": False,
    "email_on_retry": False,
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
}


DATA_DIR = "/tmp/sales_data"


def generate_data():
    """Generate three years of sales data and return the file paths by data type"""
    import random
    import numpy as np
    from utils.data_generator import RealisticSalesDataGenerator

    # Same data on every run, so runs can be compared with each other
    random.seed(42)
    np.random.seed(42)

    generator = RealisticSalesDataGenerator(
        start_date="2019-01-01", end_date="2021-12-31"
    )
    return generator.generate_sales_data(output_dir=DATA_DIR)


@dag(
    schedule="@weekly",
    start_date=datetime(2025, 7, 22),
    catchup=False,
    max_active_runs=1,  # runs share /tmp/sales_data, so they must not overlap
    default_args=default_args,
    description="Train sales forecasting models",
    tags=["ml", "training", "sales"],
)
def sales_forecast_training():
    @task()
    def extract_data_task():
        print("Generating realistic sales data...")
        file_paths = generate_data()
        total_files = sum(len(paths) for paths in file_paths.values())
        print(f"Generated {total_files} files:")
        for data_type, paths in file_paths.items():
            print(f"  - {data_type}: {len(paths)} files")
        return {
            "data_output_dir": DATA_DIR,
            "file_paths": file_paths,
            "total_files": total_files,
        }

    @task()
    def validate_data_task(extract_result):
        file_paths = extract_result["file_paths"]
        total_rows = 0
        issues_found = []
        if not file_paths.get("sales"):
            raise AirflowFailException("No sales files were generated")
        print(f"Validating {len(file_paths['sales'])} sales files...")
        for i, sales_file in enumerate(file_paths["sales"]):
            df = pd.read_parquet(sales_file)
            if i == 0:
                print(f"Sales data columns: {df.columns.tolist()}")
            if df.empty:
                issues_found.append(f"Empty file: {sales_file}")
                continue
            required_cols = [
                "date",
                "store_id",
                "product_id",
                "quantity_sold",
                "revenue",
            ]
            missing_cols = set(required_cols) - set(df.columns)
            if missing_cols:
                issues_found.append(f"Missing columns in {sales_file}: {missing_cols}")
                continue
            total_rows += len(df)
            if df[required_cols].isnull().any().any():
                issues_found.append(f"Missing values in {sales_file}")
            if df["quantity_sold"].min() < 0:
                issues_found.append(f"Negative quantities in {sales_file}")
            if df["revenue"].min() < 0:
                issues_found.append(f"Negative revenue in {sales_file}")
        for data_type in ["promotions", "store_events", "customer_traffic"]:
            if data_type in file_paths and file_paths[data_type]:
                sample_file = file_paths[data_type][0]
                df = pd.read_parquet(sample_file)
                print(f"{data_type} data shape: {df.shape}")
                print(f"{data_type} columns: {df.columns.tolist()}")
        validation_summary = {
            "total_files_validated": len(file_paths["sales"]),
            "total_rows": total_rows,
            "issues_found": len(issues_found),
            "issues": issues_found[:5],
        }
        if issues_found:
            print(f"Validation completed with {len(issues_found)} issues:")
            for issue in issues_found[:5]:
                print(f"  - {issue}")
            # Stop here (no retries: the same files would fail again) instead of training on bad data
            raise AirflowFailException(
                f"Data validation failed with {len(issues_found)} issue(s): {issues_found[:5]}"
            )
        print(f"Validation passed! Total rows: {total_rows}")
        return validation_summary

    @task()
    def train_models_task(extract_result, validation_summary):
        file_paths = extract_result["file_paths"]
        # The files live in the container's /tmp, so a retry after a restart finds them gone
        if not all(os.path.exists(f) for paths in file_paths.values() for f in paths):
            print("Temporary data files are missing, generating them again...")
            file_paths = generate_data()
        print("Loading sales data from multiple files...")
        sales_dfs = []
        # Three years, so the model sees every season (e.g. the Nov-Dec peak) more than once
        for i, sales_file in enumerate(file_paths["sales"]):
            df = pd.read_parquet(sales_file)
            sales_dfs.append(df)
            if (i + 1) % 10 == 0:
                print(f"  Loaded {i + 1} files...")
        sales_df = pd.concat(sales_dfs, ignore_index=True)
        print(f"Combined sales data shape: {sales_df.shape}")
        daily_sales = (
            sales_df.groupby(["date", "store_id", "product_id", "category"])
            .agg(
                {
                    "quantity_sold": "sum",
                    "revenue": "sum",
                    "cost": "sum",
                    "profit": "sum",
                    "discount_percent": "mean",
                    "unit_price": "mean",
                }
            )
            .reset_index()
        )
        daily_sales = daily_sales.rename(columns={"revenue": "sales"})
        if file_paths.get("promotions"):
            promo_df = pd.read_parquet(file_paths["promotions"][0])
            promo_summary = (
                promo_df.groupby(["date", "product_id"])["discount_percent"]
                .max()
                .reset_index()
            )
            promo_summary["has_promotion"] = 1
            daily_sales = daily_sales.merge(
                promo_summary[["date", "product_id", "has_promotion"]],
                on=["date", "product_id"],
                how="left",
            )
            daily_sales["has_promotion"] = daily_sales["has_promotion"].fillna(0)
        if "has_promotion" not in daily_sales.columns:  # optional input was not available
            daily_sales["has_promotion"] = 0
        print(f"Final training data shape: {daily_sales.shape}")
        print(f"Columns: {daily_sales.columns.tolist()}")
        trainer = ModelTrainer()
        # quantity_sold and profit are deliberately left out: they are outcomes of the same
        # day's sales (unknown when forecasting), so using them as features leaks the target.
        # customer_traffic is left out for the same reason: tomorrow's visitors are unknown.
        # With it the test error looked like 8%, but real 30-day forecasts were 50% off.
        store_daily_sales = (
            daily_sales.groupby(["date", "store_id"])
            .agg(
                {
                    "sales": "sum",
                    "has_promotion": "mean",
                }
            )
            .reset_index()
        )
        store_daily_sales["date"] = pd.to_datetime(store_daily_sales["date"])
        train_df, val_df, test_df = trainer.prepare_data(
            store_daily_sales,
            target_col="sales",
            date_col="date",
            group_cols=["store_id"],
            categorical_cols=["store_id"],
        )
        print(
            f"Train shape: {train_df.shape}, Val shape: {val_df.shape}, Test shape: {test_df.shape}"
        )
        results = trainer.train_all_models(
            train_df, val_df, test_df, target_col="sales", use_optuna=True
        )
        from forecasting.backtest import backtest

        backtest_metrics = backtest(
            trainer, store_daily_sales, first_date=test_df["date"].min() + timedelta(days=1)
        )
        client = MLflowManager().client
        for metric, value in backtest_metrics.items():
            client.log_metric(trainer.run_id, metric, value)
            print(f"{metric}: {value:.2f}")
        for model_name, model_results in results.items():
            if "metrics" in model_results:
                print(f"\n{model_name} metrics:")
                for metric, value in model_results["metrics"].items():
                    print(f"  {metric}: {value:.4f}")
        print("\nVisualization charts have been generated and saved to MLflow/MinIO")
        print("Charts include:")
        print("  - Model metrics comparison")
        print("  - Predictions vs actual values")
        print("  - Residuals analysis")
        print("  - Error distribution")
        print("  - Feature importance comparison")
        serializable_results = {}
        for model_name, model_results in results.items():
            serializable_results[model_name] = {
                "metrics": model_results.get("metrics", {})
            }
        # The run has already ended here, so take the id recorded by the trainer
        return {
            "training_results": serializable_results,
            "mlflow_run_id": trainer.run_id,
            "backtest": backtest_metrics,
        }

    @task()
    def evaluate_models_task(training_result):
        results = training_result["training_results"]
        mlflow_manager = MLflowManager()
        best_model_name = None
        best_rmse = float("inf")
        for model_name, model_results in results.items():
            if "metrics" in model_results and "rmse" in model_results["metrics"]:
                if model_results["metrics"]["rmse"] < best_rmse:
                    best_rmse = model_results["metrics"]["rmse"]
                    best_model_name = model_name
        if best_model_name is None:
            raise AirflowFailException("No model produced a valid RMSE")
        print(f"Best model: {best_model_name} with RMSE: {best_rmse:.4f}")
        # Register the models from the run this DAG just trained. (Metrics are logged as
        # xgboost_rmse / lightgbm_rmse / ensemble_rmse, there is no plain "rmse" metric.)
        best_run_id = training_result.get("mlflow_run_id")
        if not best_run_id:
            best_run_id = mlflow_manager.get_best_model(
                metric="ensemble_rmse", ascending=True
            )["run_id"]
        return {"best_model": best_model_name, "best_run_id": best_run_id}

    @task()
    def register_best_model_task(evaluation_result):
        run_id = evaluation_result["best_run_id"]
        mlflow_manager = MLflowManager()
        model_versions = {}
        for model_name in ["xgboost", "lightgbm"]:
            version = mlflow_manager.register_model(run_id, model_name)
            model_versions[model_name] = version
            print(f"Registered {model_name} version: {version}")
        return model_versions

    @task()
    def transition_to_production_task(model_versions):
        mlflow_manager = MLflowManager()
        for model_name, version in model_versions.items():
            mlflow_manager.transition_model_stage(model_name, version, "Production")
            print(f"Transitioned {model_name} v{version} to Production")
        return "Models transitioned to production"

    @task()
    def generate_performance_report_task(training_result, validation_summary):
        results = training_result["training_results"]
        report = {
            "timestamp": datetime.now().isoformat(),
            "data_summary": {
                "total_rows": (
                    validation_summary.get("total_rows", 0) if validation_summary else 0
                ),
                "files_validated": (
                    validation_summary.get("total_files_validated", 0)
                    if validation_summary
                    else 0
                ),
                "issues_found": (
                    validation_summary.get("issues_found", 0)
                    if validation_summary
                    else 0
                ),
                "issues": (
                    validation_summary.get("issues", []) if validation_summary else []
                ),
            },
            "model_performance": {},
            "backtest": training_result.get("backtest", {}),
        }
        if results:
            for model_name, model_results in results.items():
                if "metrics" in model_results:
                    report["model_performance"][model_name] = model_results["metrics"]
        # Keep the report with the run in MLflow (a file in /tmp would be lost)
        run_id = training_result["mlflow_run_id"]
        MLflowManager().client.log_dict(run_id, report, "reports/performance_report.json")
        print("Performance report generated")
        print(f"Models trained: {list(report['model_performance'].keys())}")
        return report

    # Task dependencies using function calls
    extract_result = extract_data_task()
    validation_summary = validate_data_task(extract_result)
    training_result = train_models_task(extract_result, validation_summary)
    evaluation_result = evaluate_models_task(training_result)
    model_versions = register_best_model_task(evaluation_result)
    transition = transition_to_production_task(model_versions)
    report = generate_performance_report_task(training_result, validation_summary)
    cleanup = BashOperator(
        task_id="cleanup",
        bash_command=f"rm -rf {DATA_DIR}",
        trigger_rule="all_done",  # also free the disk space when training failed
    )
    # Directly after training, so a failure in any other branch still fails the whole run
    training_result >> cleanup


sales_forecast_training_dag = sales_forecast_training()
