import mlflow
import mlflow.sklearn
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np
from typing import Dict
from logger import get_logger

logger = get_logger(__name__)


class ModelTrainer:
    def __init__(self, config):
        self.config = config
        self.model = LinearRegression(**self.config.MODEL_PARAMS)

    def train(self, X_train: np.ndarray, y_train: np.ndarray):
        try:
            self.model.fit(X_train, y_train)
            logger.info("Model training completed successfully")
        except Exception as e:
            logger.error(f"Error training model: {str(e)}")
            raise

    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, float]:
        try:
            y_pred = self.model.predict(X_test)
            metrics = {
                'mse': mean_squared_error(y_test, y_pred),
                'r2': r2_score(y_test, y_pred)
            }

            logger.info(f"Model Performance:")
            logger.info(f"MSE: {metrics['mse']:.4f}")
            logger.info(f"R2 Score: {metrics['r2']:.4f}")

            return metrics
        except Exception as e:
            logger.error(f"Error evaluating model: {str(e)}")
            raise

    def log_to_mlflow(self, metrics: Dict[str, float], feature_names: list):
        print("Trying to log.")
        try:
            # Log parameters
            mlflow.log_param("test_size", self.config.TEST_SIZE)
            mlflow.log_param("random_state", self.config.RANDOM_STATE)
            mlflow.log_param("feature_count", len(feature_names))
            mlflow.log_param("features", feature_names)

            # Log metrics
            mlflow.log_metrics(metrics)

            # Log model with signature and input example
            mlflow.sklearn.log_model(
                self.model,
                "model",
                registered_model_name=self.config.MODEL_NAME,
            )
            logger.info("Successfully logged to MLflow")
        except Exception as e:
            logger.error(f"Error logging to MLflow: {str(e)}")
            raise
