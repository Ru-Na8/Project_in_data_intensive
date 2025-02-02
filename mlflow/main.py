import mlflow
from config import Config
from loader import DataLoader
from preprocessor import DataPreprocessor
from model import ModelTrainer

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
        x, y = data_loader.split_features_target(df)

        # Preprocess data
        processed_data = preprocessor.preprocess_data(x, y)
        features = preprocessor.get_features(x)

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
            model_trainer.log_to_mlflow(metrics, features)
    except Exception as e:
        print(f"Error in training pipeline: {str(e)}")
        raise

if __name__ == "__main__":
    main()