import mlflow
import mlflow.pyfunc
import pandas as pd
import numpy as np
from scipy import stats
from sklearn.preprocessing import StandardScaler


class LinearRegressionService:
    def __init__(self, model:str, mlflow_uri: str = None):
        """Initialize the service with a dictionary of model URIs."""
        if mlflow_uri:
            mlflow.set_tracking_uri(mlflow_uri)
        
        self.model = model
        self.loaded_model = None  
    
    def _load_model_(self):
        if self.loaded_model:
            return self.loaded_model
    
        self.loaded_model = mlflow.pyfunc.load_model(self.model)
        return self.loaded_model
       
    
    def get_predict(self, input_data):
        """Make a prediction using a specific loaded model."""
        model = self._load_model_()  
        return model.predict(input_data).tolist()
    
    