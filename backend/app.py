from fastapi import FastAPI
from service.model_service import ModelService
from controller.regression_controller import RegressionController
import config

app = FastAPI()

models = {
   "foo": config.MODEL_URI_1,
}

mlflow_server_url = config.MLflow_URI
model_service = ModelService(models=models, mlflow_uri=mlflow_server_url)

regression_controller = RegressionController(model_service=model_service)
app.include_router(regression_controller.router)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=5000)
