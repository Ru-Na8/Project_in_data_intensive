import pandas as pd
from typing import Tuple

class DataLoader:
    def __init__(self, config):
        self.config = config

    def load_data(self) -> pd.DataFrame:
        try:
            df = pd.read_excel(self.config.DATA_PATH)
            print(f"Successfully loaded data from {self.config.DATA_PATH}")
            print(f"Data shape: {df.shape}")
            return df
        except Exception as e:
            print(f"Error loading data: {str(e)}")
            raise

    def split_features_target(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        try:
            X = df.iloc[:, :self.config.TARGET_COLUMN]
            y = df.iloc[:, self.config.TARGET_COLUMN]
            print("Successfully split features and target")
            return X, y
        except Exception as e:
            print(f"Error splitting features and target: {str(e)}")
            raise