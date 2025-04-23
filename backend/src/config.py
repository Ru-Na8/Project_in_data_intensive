import os

MLFLOW_URI = "http://127.0.0.1:4800"
EXPERT_SCORE_CHAMPION = "models:/ChampionModel@expert_score_champion"
WEAKEST_LINK_CHAMPION = "models:/ChampionModel@weakest_link_champion"
POSE_STORAGE_PATH = os.getenv("DATA_STORAGE_PATH", "training_data")
POSE_MODEL_XY_URI = "models:/MovenetToKinect@XY_champion"
POSE_MODEL_Z_URI = "models:/2dTo3d@z_champion"