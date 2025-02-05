from fastapi import FastAPI
from service.linear_regression_service import LinearRegressionService
from controller.regression_controller import RegressionController
import config
from fastapi.middleware.cors import CORSMiddleware


app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:4173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = config.MODEL_URI_1

mlflow_server_url = config.MLflow_URI
linear_regression_service = LinearRegressionService(model=model, mlflow_uri=mlflow_server_url)

regression_controller = RegressionController(linear_regression_service=linear_regression_service)
app.include_router(regression_controller.router)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=5000)
