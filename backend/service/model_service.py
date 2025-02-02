import mlflow
import mlflow.pyfunc
import pandas as pd

class ModelService:
    def __init__(self, models: dict, mlflow_uri: str = None):
        """Initialize the service with a dictionary of model URIs."""
        if mlflow_uri:
            mlflow.set_tracking_uri(mlflow_uri)
        
        self.models = models
        self.loaded_models = {}  
    
    def load_model(self, model_name: str):
        """Load a specific model from MLflow, or return the cached model if already loaded."""
    
        if model_name in self.loaded_models:
            return self.loaded_models[model_name]
        
        model_uri = self.models.get(model_name)
        if model_uri:
            model = mlflow.pyfunc.load_model(model_uri)

            self.loaded_models[model_name] = model
            return model
        else:
            raise ValueError(f"Model '{model_name}' not found in available models")
    
    def predict(self, model_name: str, features: dict):
        """Make a prediction using a specific loaded model."""
        model = self.load_model(model_name)  
        input_data = self._prepare_input(features)
        return model.predict(input_data).tolist()
    
    def _prepare_input(self, features: dict):
        """Prepare the input features before prediction if needed."""
        return pd.DataFrame(features)