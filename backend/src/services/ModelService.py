import logging
from typing import Optional, Any
import mlflow
import mlflow.pyfunc

logger = logging.getLogger(__name__)


class ModelService:
    def __init__(self, model_uri: str, mlflow_uri: str, service_name: str) -> None:
        try:
            if not model_uri:
                raise ValueError("The 'model_uri' parameter cannot be empty.")
            if not mlflow_uri:
                raise ValueError("The 'mlflow_uri' parameter cannot be empty.")

            mlflow.set_tracking_uri(mlflow_uri)
            self.model_uri = model_uri
            self.loaded_model: Optional[Any] = None
            logger.info(f"{service_name} Initialization successful")
        except Exception as e:
            logger.error(f"Error Initializing {service_name}: {str(e)}", exc_info=True)
            raise

    def __load_model(self) -> Any:
        if self.loaded_model:
            return self.loaded_model

        try:
            self.loaded_model = mlflow.pyfunc.load_model(self.model_uri)
            logger.info("Model loaded successfully")
            return self.loaded_model
        except Exception as e:
            logger.error(f"Error loading Model: {str(e)}", exc_info=True)
            raise

    def get_prediction(self, input_data: Any) -> Any:
        model = self.__load_model()
        try:
            prediction = model.predict(input_data)
            return prediction.tolist()
        except ValueError as e:
            logger.error(
                f"Prediction Error. Feature Names Missmatch: {str(e)}", exc_info=True
            )
        except Exception as e:
            logger.error(f"Unexpected Prediction Error: {str(e)}", exc_info=True)
