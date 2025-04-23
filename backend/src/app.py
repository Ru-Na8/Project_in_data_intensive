import logging
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

import mlflow
import config
from controllers.ClassificationController import ClassificationController
from controllers.PoseController import PoseController
from controllers.RegressionController import RegressionController
from services.ClassificationService import ClassificationService
from services.LinearRegressionService import LinearRegressionService
from services.PoseService import PoseService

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
    mlflow.set_tracking_uri(mlflow_server_url)
    logger.info(f"MLflow server URL configured: {mlflow_server_url}")

    linear_regression_service = LinearRegressionService(
        model_uri=config.EXPERT_SCORE_CHAMPION,
        mlflow_uri=mlflow_server_url
    )
    regression_controller = RegressionController(linear_regression_service)

    classification_service = ClassificationService(
        model_uri=config.WEAKEST_LINK_CHAMPION,
        mlflow_uri=mlflow_server_url
    )
    classification_controller = ClassificationController(classification_service)

    pose_service = PoseService(
        storage_path=config.POSE_STORAGE_PATH,
        model_xy_uri=config.POSE_MODEL_XY_URI,
        model_z_uri=config.POSE_MODEL_Z_URI,
        scaler_mn_xy_path="utils/scaler_movenet_xy.pkl",  # Path to scaler_movenet_xy.pkl
        scaler_kc_xy_path="utils/scaler_kinect_xy.pkl",  # Path to scaler_kinect_xy.pkl
        scaler_kc_xy2z_path="utils/scaler_kinect_xy_for_z.pkl",  # Path to scaler_kinect_xy_for_z.pkl
        scaler_kc_z_path="utils/scaler_kinect_z.pkl"  # Path to scaler_kinect_z.pkl
    )

    pose_controller = PoseController(pose_service)

    app.include_router(regression_controller.router)
    app.include_router(classification_controller.router)
    app.include_router(pose_controller.router)
    logger.info("Routers initialized successfully")

except Exception as e:
    logger.critical(f"Failed to initialize application: {e}", exc_info=True)
    raise

if __name__ == "__main__":
    logger.info("Starting application on 0.0.0.0:5000")

    uvicorn.run(app, host="0.0.0.0", port=5000)
