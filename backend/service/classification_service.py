import mlflow
import mlflow.pyfunc


class ClassificationService:
    def __init__(self, model:str, mlflow_uri: str = None):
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
    
    
    
    