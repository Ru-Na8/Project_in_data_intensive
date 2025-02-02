import mlflow
import mlflow.sklearn
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np
from typing import Dict

class ModelTrainer:
    def __init__(self, config):
        self.config = config
        self.model = LinearRegression(**self.config.MODEL_PARAMS)

    def train(self, x_train: np.ndarray, y_train: np.ndarray):
        self.model.fit(x_train, y_train)

    def evaluate(self, x_test: np.ndarray, y_test: np.ndarray) -> Dict[str, float]:
        y_pred = self.model.predict(x_test)
        metrics = {
            'mse': mean_squared_error(y_test, y_pred),
            'r2': r2_score(y_test, y_pred)
        }
        return metrics

    def log_to_mlflow(self, metrics: Dict[str, float], features):
        mlflow.log_metrics(metrics)
        mlflow.log_param("test_size", self.config.TEST_SIZE)
        mlflow.log_param("random_state", self.config.RANDOM_STATE)
        mlflow.log_param("feature_count", len(features))
        mlflow.log_param("features", features)
        mlflow.sklearn.log_model( self.model, "model", registered_model_name=self.config.MODEL_NAME )
