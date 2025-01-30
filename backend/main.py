from app import FlaskApp
from model_service import ModelService
import config

def create_app():
    """Create and return the Flask app with dependencies injected."""
    models = {
        "model1": config.MODEL_URI_1,  # Path to your first model
        "model2": config.MODEL_URI_2,  # Path to your second model
    }

    mlflow_server_url = config.MLflow_URI 
    model_service = ModelService(models=models, mlflow_uri=mlflow_server_url)

    return FlaskApp(model_service)

if __name__ == '__main__':
    app = create_app()
    app.run(debug=True)
