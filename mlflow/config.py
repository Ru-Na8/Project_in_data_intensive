import os

class Config:

    DATA_PATH = f"{os.getcwd()}/mlflow/data.xls"
    TARGET_COLUMN = -1
    TEST_SIZE = 0.2
    RANDOM_STATE = 42

    MLFLOW_TRACKING_URI = "http://212.85.84.91:4800"
    EXPERIMENT_NAME = "Papaya"
    MODEL_NAME = "linear_regression_model"
    RUN_NAME = "linear_regression_run"

    MODEL_PARAMS = {
        "fit_intercept": True,
        "copy_X": True,
        "n_jobs": -1,
        "positive": False
    }
