"""
Simplified model loader for Streamlit UI
"""

import os
import sys
import joblib
import mlflow
import logging
from datetime import datetime
from typing import Dict, Any, Optional
import numpy as np

logger = logging.getLogger(__name__)

# The project's include/ folder holds the shared predictor and the EnsembleModel class that the
# pickled ensemble needs. docker-compose mounts it at the first path; the second is the repo.
for _include in ("/usr/local/airflow/include",
                 os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "include")):
    if os.path.isdir(_include):
        if _include not in sys.path:
            sys.path.append(_include)
        break


# Fail within seconds, not minutes, when the MLflow server is down
os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "2")


class SimpleModelLoader:
    """Simplified model loader that works with pickled models"""
    
    def __init__(self):
        self.mlflow_uri = os.getenv('MLFLOW_TRACKING_URI', 'http://localhost:5001')
        mlflow.set_tracking_uri(self.mlflow_uri)
        
        self.models = {}
        self.scalers = None
        self.encoders = None
        self.feature_cols = None
        self.metrics = {}  # scores logged by the training run
        self.trained_at = None
        self.loaded = False
        self.last_error = None  # why the last load failed, shown in the app
        
    def load_models_from_run(self, run_id: str) -> bool:
        """Load everything a forecast needs from an MLflow run.

        Nothing is replaced until all files have loaded, so a failed reload keeps the models
        that were already working.
        """
        self.last_error = None
        try:
            logger.info(f"Loading models from run: {run_id}")
            local_dir = f"/tmp/mlflow_models/{run_id}"
            os.makedirs(local_dir, exist_ok=True)
            path = mlflow.artifacts.download_artifacts(run_id=run_id, dst_path=local_dir)
            
            def load(*parts):
                file_path = os.path.join(path, *parts)
                if not os.path.exists(file_path):
                    raise FileNotFoundError(f"run {run_id[:8]} has no {'/'.join(parts)}")
                return joblib.load(file_path)
            
            run = mlflow.get_run(run_id)
            scalers = load("scalers.pkl")
            encoders = load("encoders.pkl")
            feature_cols = load("feature_cols.pkl")
            models = {name: load("models", name, f"{name}_model.pkl") for name in ("xgboost", "lightgbm")}
            try:
                models["ensemble"] = load("models", "ensemble", "ensemble_model.pkl")
            except Exception as e:
                logger.warning(f"Could not load the trained ensemble, using equal weights: {e}")
                from .ensemble_model_standalone import EnsembleModel
                models["ensemble"] = EnsembleModel(dict(models), {"xgboost": 0.5, "lightgbm": 0.5})
            
            self.scalers, self.encoders, self.feature_cols, self.models = scalers, encoders, feature_cols, models
            self.metrics = dict(run.data.metrics)
            self.trained_at = datetime.fromtimestamp(run.info.start_time / 1000)
            self.loaded = True
            return True
            
        except Exception as e:
            self.last_error = "The trained model could not be loaded. The app log has the details."
            logger.exception("Error loading models")
            return False
    
    def get_latest_run(self) -> Optional[str]:
        """Get the latest successful run ID, or None (see last_error for the reason)"""
        self.last_error = None
        try:
            exp = mlflow.get_experiment_by_name("sales_forecasting")
            runs = mlflow.search_runs(
                experiment_ids=[exp.experiment_id],
                filter_string="status = 'FINISHED'",
                order_by=["start_time DESC"],
                max_results=1
            ) if exp else []
            if len(runs) > 0:
                return runs.iloc[0]['run_id']
            self.last_error = "There is no trained model yet."
        except Exception as e:
            logger.exception("Error getting latest run")
            self.last_error = "The model storage (MLflow) is not answering. It may still be starting."
        return None
    
    def predict_ensemble(self, X: np.ndarray) -> np.ndarray:
        """Make ensemble predictions by averaging available models"""
        predictions = []
        
        if 'xgboost' in self.models:
            predictions.append(self.models['xgboost'].predict(X))
            
        if 'lightgbm' in self.models:
            predictions.append(self.models['lightgbm'].predict(X))
        
        if predictions:
            return np.mean(predictions, axis=0)
        else:
            raise ValueError("No models available for prediction")
    
    def predict(self, X: np.ndarray, model_type: str = 'ensemble') -> np.ndarray:
        """Make predictions with specified model"""
        if model_type == 'ensemble':
            # Check if we have a saved ensemble model
            if 'ensemble' in self.models:
                return self.models['ensemble'].predict(X)
            else:
                # Fall back to creating ensemble on the fly
                return self.predict_ensemble(X)
        elif model_type in self.models:
            return self.models[model_type].predict(X)
        else:
            raise ValueError(f"Model type '{model_type}' not available")