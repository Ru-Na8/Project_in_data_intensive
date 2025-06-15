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

# Import existing pose services
from services.KeypointStorageService import KeypointStorageService
from services.FeatureEngineeringService import FeatureEngineeringService
from services.ExerciseDetectionService import ExerciseDetectionService
from services.Pose2Dto3DService import Pose2Dto3DService
from services.PoseOrchestratorService import PoseOrchestratorService

# Import form classification and performance scoring services
from services.SquatFormClassificationService import SquatFormClassificationService
from services.SquatPerformanceScoringService import SquatPerformanceScoringService

# Import feedback service
from services.SquatFeedbackService import SquatFeedbackService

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

    # Initialize existing services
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

    # Initialize pose-related services
    # 1. Keypoint Storage Service
    keypoint_storage_service = KeypointStorageService(
        storage_path=config.POSE_STORAGE_PATH
    )
    
    # 2. Feature Engineering Service
    feature_engineering_service = FeatureEngineeringService()

    # 3. Exercise Detection Service
    exercise_detection_service = ExerciseDetectionService(
        exercise_model_path=config.SEQUENCE_DETECTOR_URI,
        exercise_scaler_path=config.SQUAT_SEQUENCE_CUT_MOVENET_SCALER_PATH,
        threshold_path=config.OPTIMAL_THRESHOLD_MOVENET_PATH,
        window_size=40,
        stride=1,
        conf_threshold=0.7,
        min_duration=9,
        smooth_window=11,
        smooth_poly_order=2,
        mlflow_uri=mlflow_server_url
    )
    
    # 4. Pose 2D to 3D Service
    pose_2d_to_3d_service = Pose2Dto3DService(
        model_xy_uri=config.POSE_TRANSFORMER_URI,
        model_z_uri=config.DEPTH_ESTIMATOR_URI,
        scaler_mn_xy_path=config.SCALER_MN_XY_PATH,
        scaler_kc_xy_path=config.SCALER_KC_XY_PATH,
        scaler_kc_xy2z_path=config.SCALER_KC_XY2Z_PATH,
        scaler_kc_z_path=config.SCALER_KC_Z_PATH,
        mlflow_uri=mlflow_server_url
    )
    
    # 5. Squat Form Classification Service
    squat_form_classification_service = SquatFormClassificationService(
        model_uri=config.FORM_CLASSIFIER_URI,
        scaler_path=config.FORM_CLASSIFIER_SCALER_PATH,
        mlflow_uri=mlflow_server_url,
        classification_threshold=0.90  
    )
    
    # 6. Squat Performance Scoring Service
    squat_performance_scoring_service = SquatPerformanceScoringService(
        model_uri=config.PERFORMANCE_SCORER_URI,
        scaler_path=config.PERFORMANCE_SCORER_SCALER_PATH,
        mlflow_uri=mlflow_server_url,
        sequence_length=125
    )
    
    # 7. Squat Feedback Service
    squat_feedback_service = SquatFeedbackService()
    
    # 8. Pose Orchestrator Service 
    pose_orchestrator_service = PoseOrchestratorService(
        keypoint_storage_service=keypoint_storage_service,
        feature_engineering_service=feature_engineering_service,
        exercise_detection_service=exercise_detection_service,
        pose_2d_to_3d_service=pose_2d_to_3d_service,
        squat_form_classification_service=squat_form_classification_service,
        squat_performance_scoring_service=squat_performance_scoring_service,
        squat_feedback_service=squat_feedback_service,  
        process_all_frames=False  
    )

    # Create Pose Controller with orchestrator
    pose_controller = PoseController(pose_orchestrator_service)

    # Include routers
    app.include_router(regression_controller.router)
    app.include_router(classification_controller.router)
    app.include_router(pose_controller.router)
    logger.info("All routers initialized successfully including form classification, performance scoring, and detailed feedback")

except Exception as e:
    logger.critical(f"Failed to initialize application: {e}", exc_info=True)
    raise

if __name__ == "__main__":
    logger.info("Starting application on 0.0.0.0:5000")
    uvicorn.run(app, host="0.0.0.0", port=5000)
