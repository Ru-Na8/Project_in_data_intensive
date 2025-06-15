import os

# Get the directory where this config file is located
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MLFLOW_URI = "http://127.0.0.1:4800"
EXPERT_SCORE_CHAMPION = "models:/ChampionModel@expert_score_champion"
WEAKEST_LINK_CHAMPION = "models:/ChampionModel@weakest_link_champion"
POSE_STORAGE_PATH = os.getenv("DATA_STORAGE_PATH", "training_data")

# Model URIs for 2D to 3D conversion
POSE_TRANSFORMER_URI = "models:/PoseCoordinateTransformer@coordinate_transformer_champion"
DEPTH_ESTIMATOR_URI = "models:/PoseDepthEstimator@depth_estimator_champion"

# Model URI for exercise detection
SEQUENCE_DETECTOR_URI = "models:/SquatSequenceDetector@sequence_detector_champion"

# Model URI for good vs bad squat
FORM_CLASSIFIER_URI = "models:/SquatFormClassifier@form_classifier_champion"

# Model URI for performance scoring
PERFORMANCE_SCORER_URI = "models:/SquatPerformanceScorer@performance_scorer_champion"

# Scaler paths for 2D to 3D conversion - now with absolute paths
SCALER_MN_XY_PATH = os.path.join(BASE_DIR, "utils", "scaler_movenet_xy.pkl")
SCALER_KC_XY_PATH = os.path.join(BASE_DIR, "utils", "scaler_kinect_xy.pkl")
SCALER_KC_XY2Z_PATH = os.path.join(BASE_DIR, "utils", "scaler_kinect_xy_for_z.pkl")
SCALER_KC_Z_PATH = os.path.join(BASE_DIR, "utils", "scaler_kinect_z.pkl")

# Exercise detection scaler and threshold paths - now with absolute paths
OPTIMAL_THRESHOLD_MOVENET_PATH = os.path.join(BASE_DIR, "utils", "optimal_threshold_movenet.pkl")
SQUAT_SEQUENCE_CUT_MOVENET_SCALER_PATH = os.path.join(BASE_DIR, "utils", "squat_sequence_cut_movenet_scaler.pkl")

# Form classification scaler - now with absolute path
FORM_CLASSIFIER_SCALER_PATH = os.path.join(BASE_DIR, "utils", "squat_classification_cnn_scaler.pkl")

# Performance scoring scaler - now with absolute path
PERFORMANCE_SCORER_SCALER_PATH = os.path.join(BASE_DIR, "utils", "score_features_scaler.pkl")
