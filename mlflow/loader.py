"""
Data loading functionality
"""

import pandas as pd
from typing import Tuple
import logging
from logger import get_logger

logger = get_logger(__name__)


class DataLoader:
    def __init__(self, config):
        self.config = config

    def load_data(self) -> pd.DataFrame:
        """
        Load data from Excel file
        """
        try:
            df = pd.read_excel(self.config.DATA_PATH)
            logger.info(f"Successfully loaded data from {self.config.DATA_PATH}")
            logger.info(f"Data shape: {df.shape}")
            return df
        except Exception as e:
            logger.error(f"Error loading data: {str(e)}")
            raise

    def split_features_target(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Split dataframe into features and target
        """
        try:
            X = df.iloc[:, :self.config.TARGET_COLUMN]
            y = df.iloc[:, self.config.TARGET_COLUMN]
            logger.info("Successfully split features and target")
            return X, y
        except Exception as e:
            logger.error(f"Error splitting features and target: {str(e)}")
            raise