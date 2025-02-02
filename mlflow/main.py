"""
Main script to run the training pipeline
"""

import mlflow
from config import Config
from loader import DataLoader
from preprocessor import DataPreprocessor
from model import ModelTrainer
from logger import get_logger

logger = get_logger(__name__)


def main():
    try:
        # Initialize MLflow
        mlflow.set_tracking_uri(Config.MLFLOW_TRACKING_URI)
        mlflow.set_experiment(Config.EXPERIMENT_NAME)

        # Initialize components
        data_loader = DataLoader(Config)
        preprocessor = DataPreprocessor(Config)
        model_trainer = ModelTrainer(Config)

        # Load data
        df = data_loader.load_data()
        X, y = data_loader.split_features_target(df)

        # Preprocess data
        processed_data = preprocessor.preprocess_data(X, y)
        feature_names = preprocessor.get_feature_names(X)

        # Train and evaluate model
        with mlflow.start_run(run_name=Config.RUN_NAME):
            model_trainer.train(
                processed_data['X_train'],
                processed_data['y_train']
            )

            metrics = model_trainer.evaluate(
                processed_data['X_test'],
                processed_data['y_test']
            )

            # Log to MLflow
            model_trainer.log_to_mlflow(metrics, feature_names)

        logger.info("Training pipeline completed successfully")

    except Exception as e:
        logger.error(f"Error in training pipeline: {str(e)}")
        raise


if __name__ == "__main__":
    main()