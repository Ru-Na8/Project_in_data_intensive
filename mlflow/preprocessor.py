import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from typing import Dict

"""
Features are correlated, some are even identical - To be checked and removed.
"""

class DataPreprocessor:
    def __init__(self, config):
        self.config = config
        self.scaler = StandardScaler()

    def preprocess_data(self, x: pd.DataFrame, y: pd.Series) -> Dict[str, np.ndarray]:
        try:
            x = x.dropna()
            y = y[x.index]

            # Split data
            x_train, x_test, y_train, y_test = train_test_split(
                x, y,
                test_size=self.config.TEST_SIZE,
                random_state=self.config.RANDOM_STATE
            )

            # Scale features
            x_train_scaled = self.scaler.fit_transform(x_train)
            x_test_scaled = self.scaler.transform(x_test)

            return {
                'X_train': x_train_scaled,
                'X_test': x_test_scaled,
                'y_train': y_train,
                'y_test': y_test
            }

        except Exception as e:
            print(f"Error preprocessing data: {str(e)}")
            raise

    def get_features(self, x: pd.DataFrame) -> list:
        return x.columns.tolist()
