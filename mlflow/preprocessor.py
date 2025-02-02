import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from typing import Tuple, Dict
from logger import get_logger

logger = get_logger(__name__)


class DataPreprocessor:
    def __init__(self, config):
        self.config = config
        self.scaler = StandardScaler()

    def preprocess_data(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, np.ndarray]:
        try:
            X = X.dropna()
            y = y[X.index]

            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y,
                test_size=self.config.TEST_SIZE,
                random_state=self.config.RANDOM_STATE
            )

            # Scale features
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_test_scaled = self.scaler.transform(X_test)

            logger.info("Data preprocessing completed successfully")

            return {
                'X_train': X_train_scaled,
                'X_test': X_test_scaled,
                'y_train': y_train,
                'y_test': y_test
            }

        except Exception as e:
            logger.error(f"Error preprocessing data: {str(e)}")
            raise

    def get_feature_names(self, X: pd.DataFrame) -> list:
        return X.columns.tolist()