from fastapi import FastAPI
from service.linear_regression_service import LinearRegressionService
from controller.regression_controller import RegressionController
from service.classification_service import ClassificationService
from controller.classification_controller import ClassificationController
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

mlflow_server_url = config.MLFLOW_URI

expert_score_model = config.EXPERT_SCORE_CHAMPION
linear_regression_service = LinearRegressionService(model = expert_score_model, mlflow_uri = mlflow_server_url)
regression_controller = RegressionController(linear_regression_service = linear_regression_service)

weakest_link_model = config.WEAKEST_LINK_CHAMPION
classification_service = ClassificationService(model = weakest_link_model, mlflow_uri = mlflow_server_url)
classification_controller = ClassificationController(classification_service = classification_service)


app.include_router(regression_controller.router)
app.include_router(classification_controller.router)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=5000)
