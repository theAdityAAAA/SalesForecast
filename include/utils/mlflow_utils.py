import os
import mlflow
import mlflow.sklearn
import mlflow.xgboost
import mlflow.lightgbm
import mlflow.pyfunc
from mlflow.tracking import MlflowClient
from typing import Dict, Any, Optional, List
import yaml
import pandas as pd
import numpy as np
from datetime import datetime
from importlib.metadata import version
import logging
import joblib
from .service_discovery import get_mlflow_endpoint, get_minio_endpoint

logger = logging.getLogger(__name__)

# include/config/ml_config.yaml, resolved from this file so it also works outside the
# Airflow container (e.g. running the tests locally). Inside Astro it is the same file.
DEFAULT_CONFIG_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config", "ml_config.yaml")


class MLflowManager:
    def __init__(self, config_path: str = DEFAULT_CONFIG_PATH):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        mlflow_config = self.config['mlflow']
        # Use service discovery to get tracking URI
        self.tracking_uri = get_mlflow_endpoint()
        
        self.experiment_name = mlflow_config['experiment_name']
        self.registry_name = mlflow_config['registry_name']
        
        mlflow.set_tracking_uri(self.tracking_uri)
        
        # Try to create experiment, with fallback
        try:
            mlflow.set_experiment(self.experiment_name)
        except Exception as e:
            logger.warning(f"Failed to set experiment {self.experiment_name}: {e}")
            # Try with localhost if initial connection failed
            if 'mlflow' in self.tracking_uri:
                self.tracking_uri = "http://localhost:5001"
                mlflow.set_tracking_uri(self.tracking_uri)
                os.environ['MLFLOW_TRACKING_URI'] = self.tracking_uri
                logger.info(f"Retrying with localhost: {self.tracking_uri}")
                try:
                    mlflow.set_experiment(self.experiment_name)
                except Exception as e2:
                    logger.error(f"Failed to connect to MLflow: {e2}")
        
        # Configure S3 endpoint for MinIO using service discovery
        os.environ['MLFLOW_S3_ENDPOINT_URL'] = get_minio_endpoint()
        os.environ['AWS_ACCESS_KEY_ID'] = os.getenv('AWS_ACCESS_KEY_ID', 'minioadmin')
        os.environ['AWS_SECRET_ACCESS_KEY'] = os.getenv('AWS_SECRET_ACCESS_KEY', 'minioadmin')
        
        self.client = MlflowClient(tracking_uri=self.tracking_uri)
        
    def start_run(self, run_name: Optional[str] = None, tags: Optional[Dict[str, str]] = None) -> str:
        if run_name is None:
            run_name = f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        run = mlflow.start_run(run_name=run_name, tags=tags)
        logger.info(f"Started MLflow run: {run.info.run_id}")
        return run.info.run_id
    
    def log_params(self, params: Dict[str, Any]):
        for key, value in params.items():
            mlflow.log_param(key, value)
    
    def log_metrics(self, metrics: Dict[str, float], step: Optional[int] = None):
        for key, value in metrics.items():
            mlflow.log_metric(key, value, step=step)
    
    def log_model(self, model, model_name: str, input_example: Optional[pd.DataFrame] = None):
        """
        Save a model to the active run.

        Every model is stored as models/<name>/<name>_model.pkl, which the Streamlit app loads.
        XGBoost and LightGBM are also logged in MLflow's own format, because the Model Registry
        only accepts that. Errors are raised: a run without its models must not look successful.
        """
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = os.path.join(tmpdir, f"{model_name}_model.pkl")
            joblib.dump(model, model_path)
            mlflow.log_artifact(model_path, artifact_path=f"models/{model_name}")

            metadata_path = os.path.join(tmpdir, f"{model_name}_metadata.yaml")
            with open(metadata_path, 'w') as f:
                yaml.dump({
                    "model_type": model_name,
                    "framework": type(model).__module__,
                    "class": type(model).__name__,
                    "timestamp": datetime.now().isoformat()
                }, f)
            mlflow.log_artifact(metadata_path, artifact_path=f"models/{model_name}")

        flavor = {"xgboost": mlflow.xgboost, "lightgbm": mlflow.lightgbm}.get(model_name)
        if flavor is not None:
            flavor.log_model(
                model,
                name=self.registry_artifact_name(model_name),
                input_example=input_example,
                pip_requirements=[f"{pkg}=={version(pkg)}" for pkg in (model_name, "scikit-learn", "numpy", "pandas")],
            )
        logger.info(f"Saved {model_name} model")

    @staticmethod
    def registry_artifact_name(model_name: str) -> str:
        """Name of the MLflow-format model inside a run (used in runs:/<id>/<name>)"""
        return f"{model_name}_model"
    
    def log_artifacts(self, artifact_path: str):
        mlflow.log_artifacts(artifact_path)
    
    def log_figure(self, figure, artifact_file: str):
        mlflow.log_figure(figure, artifact_file)
    
    def end_run(self, status: str = "FINISHED"):
        # No extra S3 sync needed: the MLflow server's artifact root is s3://mlflow-artifacts,
        # so every log_artifact() call already writes straight to MinIO.
        mlflow.end_run(status=status)
        logger.info("Ended MLflow run")
    
    def get_best_model(self, metric: str = "ensemble_rmse", ascending: bool = True) -> Dict[str, Any]:
        experiment = mlflow.get_experiment_by_name(self.experiment_name)
        runs = mlflow.search_runs(
            experiment_ids=[experiment.experiment_id],
            filter_string="attributes.status = 'FINISHED'",
            order_by=[f"metrics.{metric} {'ASC' if ascending else 'DESC'}"],
            max_results=1
        )
        
        if len(runs) == 0:
            raise ValueError("No runs found in the experiment")
        
        best_run = runs.iloc[0]
        return {
            "run_id": best_run["run_id"],
            "metrics": {col.replace("metrics.", ""): val 
                       for col, val in best_run.items() 
                       if col.startswith("metrics.")},
            "params": {col.replace("params.", ""): val 
                      for col, val in best_run.items() 
                      if col.startswith("params.")}
        }
    
    def load_model(self, model_uri: str):
        """Load model from MLflow or from artifacts"""
        try:
            return mlflow.pyfunc.load_model(model_uri)
        except:
            # Try loading from artifacts
            if "runs:/" in model_uri:
                run_id = model_uri.split("/")[1]
                artifact_path = "/".join(model_uri.split("/")[2:])
                local_path = mlflow.artifacts.download_artifacts(
                    run_id=run_id, 
                    artifact_path=f"{artifact_path}_model.pkl"
                )
                return joblib.load(local_path)
            else:
                raise ValueError(f"Cannot load model from {model_uri}")
    
    def register_model(self, run_id: str, model_name: str) -> str:
        """Add the run's model to the Model Registry and return its version number"""
        model_uri = f"runs:/{run_id}/{self.registry_artifact_name(model_name)}"
        model_version = mlflow.register_model(model_uri, f"{self.registry_name}_{model_name}")
        return str(model_version.version)
    
    def transition_model_stage(self, model_name: str, version: str, stage: str):
        """Mark a version with a stage, archiving the version that had it before.

        MLflow is replacing stages with aliases, so the matching alias (e.g. "production") is
        set too; that is what the MLflow website shows.
        """
        name = f"{self.registry_name}_{model_name}"
        self.client.transition_model_version_stage(
            name=name, version=version, stage=stage, archive_existing_versions=True
        )
        self.client.set_registered_model_alias(name, stage.lower(), version)
    
    def get_latest_model_version(self, model_name: str, stage: Optional[str] = None) -> Dict[str, Any]:
        try:
            filter_string = f"name='{self.registry_name}_{model_name}'"
            if stage:
                filter_string += f" AND current_stage='{stage}'"
            
            versions = self.client.search_model_versions(filter_string)
            if not versions:
                raise ValueError(f"No model versions found for {model_name}")
            
            latest_version = max(versions, key=lambda x: int(x.version))
            return {
                "version": latest_version.version,
                "stage": latest_version.current_stage,
                "run_id": latest_version.run_id,
                "source": latest_version.source
            }
        except:
            # Fallback to finding the best run
            best_model = self.get_best_model()
            return {
                "version": best_model["run_id"],
                "stage": "None",
                "run_id": best_model["run_id"],
                "source": f"runs:/{best_model['run_id']}/models"
            }