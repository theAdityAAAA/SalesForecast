# End-to-End Sales Forecasting MLOps Pipeline

An automated machine learning system that forecasts daily store sales. Every week, an
Apache Airflow pipeline prepares the data, trains and tunes the models, and registers the
best ones in MLflow. A Streamlit web app then uses the latest models to forecast up to
90 days ahead.

![System Architecture](docs/system_architecture.png)

## How it works

| Step | What happens | Where |
|------|--------------|-------|
| 1. Data | Generates a year of realistic daily sales for 10 stores and 20 products, with seasonality, holidays, promotions and weekend effects. Each day is saved as a partitioned Parquet file. | `include/utils/data_generator.py` |
| 2. Validation | Checks for missing columns, empty files and negative quantities or revenue. | `dags/sales_forecast_training.py` |
| 3. Features | Builds about 50 time-series features: calendar, US holidays, lags (1–30 days), rolling mean/std/min/max/median (3–30 days) and cyclical encodings. Rolling features only use earlier days, so there is no target leakage. | `include/feature_engineering/feature_pipeline.py` |
| 4. Training | Trains XGBoost and LightGBM, tunes them with Optuna, and combines them into a weighted ensemble (weights set by validation R²). | `include/ml_models/train_models.py` |
| 5. Tracking | Logs parameters, metrics (RMSE, MAE, MAPE, R²), charts and model files to MLflow. Artifacts are stored in MinIO (S3) and models are registered in the MLflow Model Registry. | `include/utils/mlflow_utils.py` |
| 6. Serving | A Streamlit app loads the latest run and forecasts day by day: each predicted day becomes history for the next one. | `ui/` |

The Airflow DAG `sales_forecast_training` runs steps 1–5 on a weekly schedule.

## Tech stack

**ML:** Python, pandas, scikit-learn, XGBoost, LightGBM, Optuna
**MLOps:** Apache Airflow (Astronomer Runtime 3), MLflow, MinIO (S3), PostgreSQL
**App and infrastructure:** Streamlit, Plotly, Docker, Docker Compose

## Run it locally

### 1. Prerequisites (one-time setup)

- **Docker Desktop.** On Windows it needs WSL 2. Run `wsl --install` in an administrator
  PowerShell, restart, then install Docker Desktop from https://www.docker.com/products/docker-desktop/.
- **Astro CLI.** Windows: `winget install -e --id Astronomer.Astro`. macOS: `brew install astro`.
- Allow Docker at least 8 GB of RAM.

### 2. Start everything

```bash
astro dev start
```

The first start takes several minutes, because it builds the Airflow image and installs
the Python packages.

| Service | URL | Login |
|---------|-----|-------|
| Airflow | http://localhost:8080 | none needed locally |
| MLflow | http://localhost:5001 | none |
| MinIO console | http://localhost:9001 | `minioadmin` / `minioadmin` |
| Streamlit app | http://localhost:8501 | none |

### 3. Train the models

In Airflow, open the `sales_forecast_training` DAG and click **Trigger**. A run takes
roughly 5–15 minutes. When it finishes, the run, its metrics and its charts appear in
MLflow under the `sales_forecasting` experiment.

### 4. Get forecasts

In the Streamlit app, click **Load/Reload Models**. Then upload a CSV with `date`,
`sales` and optionally `store_id` (e.g. `store_001`), or use the sample/manual data
tabs, and click **Run Prediction**. For the best results, give at least 30 days of
history.

### 5. Stop

```bash
astro dev stop      # keeps data
astro dev kill      # removes containers and volumes
```

## Run the tests

```bash
astro dev pytest                                # inside the Airflow image (all tests)
pytest tests/test_feature_engineering.py        # feature tests, from a local Python env
```

## Project structure

```
dags/                       Airflow DAG (weekly training pipeline)
include/
  config/ml_config.yaml     features, model parameters, train/val/test split
  data_validation/          data quality checks
  feature_engineering/      time-series feature pipeline
  ml_models/                training, ensemble, diagnostics, charts
  utils/                    data generator, MLflow and S3 helpers
ui/                         Streamlit forecasting app
tests/                      DAG and feature engineering tests
docs/ARCHITECTURE.md        detailed architecture and diagrams
docker-compose.override.yml MLflow, PostgreSQL, MinIO and Streamlit services
```

## Notes

- The training data is synthetic but realistic, generated each run, so the project works
  without any external dataset.
- `numpy`, `scikit-learn`, `xgboost`, `lightgbm`, `joblib` and `mlflow` are pinned to the
  same versions in `requirements.txt` (Airflow) and `ui/requirements.txt` (Streamlit),
  because models are saved on one side and loaded on the other. Change them together.
- The credentials in this repo (`minioadmin`, `mlflow`) are local development defaults
  only.

More detail: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
