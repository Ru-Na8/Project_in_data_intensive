import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

import config
from controllers.ClassificationController import ClassificationController
from controllers.RegressionController import RegressionController
from services.ClassificationService import ClassificationService
from services.LinearRegressionService import LinearRegressionService
from controllers.PoseController import PoseController


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler()],
)

logger = logging.getLogger(__name__)

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:4173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

try:
    mlflow_server_url = config.MLFLOW_URI
    logger.info(f"MLflow server URL configured: {mlflow_server_url}")

    expert_score_model_uri = config.EXPERT_SCORE_CHAMPION
    linear_regression_service = LinearRegressionService(
        model_uri=expert_score_model_uri, mlflow_uri=mlflow_server_url
    )
    regression_controller = RegressionController(linear_regression_service)

    weakest_link_model_uri = config.WEAKEST_LINK_CHAMPION
    classification_service = ClassificationService(
        model_uri=weakest_link_model_uri, mlflow_uri=mlflow_server_url
    )
    classification_controller = ClassificationController(classification_service)

    pose_controller = PoseController()

    app.include_router(regression_controller.router)
    app.include_router(classification_controller.router)
    app.include_router(pose_controller.router)
    logger.info("Routers initialized successfully")


except Exception as e:
    logger.critical(f"Failed to initialize application: {str(e)}", exc_info=True)
    raise

if __name__ == "__main__":
    logger.info("Starting application on 0.0.0.0:5000")
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=5000)
