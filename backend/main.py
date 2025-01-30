from app import FlaskApp
from model_service import ModelService
import config

def create_app():
    """Create and return the Flask app with dependencies injected."""
    models = {
        "model1": config.MODEL_URI_1,  
        "model2": config.MODEL_URI_2,  
    }
    model_service = ModelService(models=models)
    return FlaskApp(model_service)

if __name__ == '__main__':
    app = create_app()
    app.run(debug=True)
