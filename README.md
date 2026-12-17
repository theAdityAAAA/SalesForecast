# End-to-End Sales Forecasting MLOps Pipeline

An automated machine learning system that forecasts daily store sales. Every week, an
Apache Airflow pipeline prepares the data, trains and tunes the models, and registers
them in MLflow. A Streamlit web app then uses the latest models to forecast up to
90 days ahead.

![System Architecture](docs/system_architecture.png)

## How it works

| Step | What happens | Where |
|------|--------------|-------|
| 1. Data | Generates three years (2019–2021) of realistic daily sales for 10 stores and 20 products, with seasonality, holidays, promotions and weekend effects. Each day is saved as a partitioned Parquet file. | `include/utils/data_generator.py` |
| 2. Validation | Checks every sales file for missing columns or values, empty files and negative numbers, and stops the run if it finds any. | `dags/sales_forecast_training.py` |
| 3. Features | Builds 47 time-series features: calendar, US holidays, lags (1–30 days), rolling mean/std/min/max/median (3–30 days) and cyclical encodings. Only information known before the predicted day is used, so there is no target leakage. | `include/feature_engineering/feature_pipeline.py` |
| 4. Training | Trains XGBoost and LightGBM, tunes them with Optuna, and combines them into a weighted ensemble (weights set by validation R²). | `include/ml_models/train_models.py` |
| 5. Backtest | Makes real 30-day forecasts for past dates with the app's own code and compares them with what happened. | `include/forecasting/backtest.py` |
| 6. Tracking | Logs parameters, metrics (RMSE, MAE, MAPE, R²), charts and model files to MLflow. Artifacts are stored in MinIO (S3) and models are registered in the MLflow Model Registry. | `include/utils/mlflow_utils.py` |
| 7. Serving | A Streamlit app loads the latest run and forecasts day by day: each predicted day becomes history for the next one. | `ui/`, `include/forecasting/predictor.py` |

The Airflow DAG `sales_forecast_training` runs steps 1–6 on a weekly schedule.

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

Open the Streamlit app; it loads the latest trained model by itself. Upload a CSV with the
columns `date` and `sales` (and optionally `store_id`), type the sales in, or use the example
data. Then click **Create forecast**. Two months of daily sales or more works best.

The app repairs or explains common problems in the data: missing days, unreadable rows,
day/month/year dates, `$25,000`-style numbers, several stores in one file, and shops much
smaller or larger than the ones used for training.

### 5. Stop

```bash
astro dev stop      # keeps data
astro dev kill      # removes containers and volumes
```

## Run the tests

```bash
astro dev pytest                                # inside the Airflow image (all tests)
pytest tests --ignore=tests/dags                # everything but the DAG tests, local Python
```

## Project structure

```
dags/                       Airflow DAG (weekly training pipeline)
include/
  config/ml_config.yaml     features, model parameters, train/val/test split
  data_validation/          data quality checks
  feature_engineering/      time-series feature pipeline
  forecasting/              multi-day predictor (used by the app) and its backtest
  ml_models/                training, ensemble, diagnostics, charts
  utils/                    data generator, MLflow and S3 helpers
ui/                         Streamlit forecasting app
tests/                      DAG, feature, predictor and upload tests
docs/ARCHITECTURE.md        detailed architecture and diagrams
docker-compose.override.yml MLflow, PostgreSQL, MinIO and Streamlit services
```

## Notes

- The training data is synthetic but realistic, generated each run, so the project works
  without any external dataset.
- `numpy`, `scikit-learn`, `xgboost`, `lightgbm`, `joblib` and `mlflow` are pinned to the
  same versions in `requirements.txt` (Airflow) and `ui/requirements.txt` (Streamlit),
  because models are saved on one side and loaded on the other. Change them together.
- The app installs `xgboost-cpu`, which is the same library without the GPU files.

## Security

- All web pages are published on `127.0.0.1`, so only your own computer can open them.
- The credentials in this repo (`minioadmin`, `mlflow`) are defaults for local development.
  Change them before running this anywhere else.
- Uploads are limited to 5 MB and 200,000 rows, and are only read in memory.
- Error details go to the log, not to the page. The app's code is mounted read-only.
- Model files are Python pickles, which can run code when loaded. Only load models from your
  own MLflow server.

More detail: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
