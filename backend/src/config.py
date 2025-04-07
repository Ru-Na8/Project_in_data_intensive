# Replace this with the URIs for specific models
MLFLOW_URI = "http://127.0.0.1:4800"
EXPERT_SCORE_CHAMPION = "models:/ChampionModel@expert_score_champion"
WEAKEST_LINK_CHAMPION = "models:/ChampionModel@weakest_link_champion"

import os

DATA_STORAGE_PATH = os.getenv("DATA_STORAGE_PATH", "training_data")