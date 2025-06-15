import logging
import numpy as np
import pandas as pd
import joblib
from typing import Dict, Any
from fastapi import HTTPException

import mlflow
import mlflow.keras

logger = logging.getLogger(__name__)


class SquatPerformanceScoringService:
    """Service for scoring squat performance using the trained model"""
    
    def __init__(
        self,
        model_uri: str,
        scaler_path: str,
        mlflow_uri: str,
        sequence_length: int = 125
    ):
        """
        Initialize the squat performance scoring service
        
        Args:
            model_uri: MLflow model URI for the scoring model
            scaler_path: Path to the feature scaler pickle file
            mlflow_uri: MLflow tracking URI
            sequence_length: Expected sequence length for the model
        """
        self.model_uri = model_uri
        self.scaler_path = scaler_path
        self.sequence_length = sequence_length
        
        # Set MLflow URI
        mlflow.set_tracking_uri(mlflow_uri)
        
        # Load model and scaler
        self._load_model()
        self._load_scaler()
        
        logger.info(f"SquatPerformanceScoringService initialized with model: {model_uri}")
    
    def _load_model(self):
        """Load the scoring model from MLflow"""
        try:
            self.model = mlflow.keras.load_model(self.model_uri)
            logger.info(f"Scoring model loaded successfully from {self.model_uri}")
        except Exception as e:
            logger.error(f"Failed to load scoring model: {e}")
            raise HTTPException(status_code=500, detail=f"Failed to load scoring model: {e}")
    
    def _load_scaler(self):
        """Load the feature scaler"""
        try:
            self.scaler = joblib.load(self.scaler_path)
            logger.info(f"Feature scaler loaded successfully from {self.scaler_path}")
        except Exception as e:
            logger.error(f"Failed to load feature scaler: {e}")
            raise HTTPException(status_code=500, detail=f"Failed to load feature scaler: {e}")
    
    def convert_kinect_to_sequence(self, df_kinect: pd.DataFrame, joint_order: list) -> np.ndarray:
        """
        Convert kinect DataFrame to 3D sequence array
        
        Args:
            df_kinect: DataFrame with kinect joint data
            joint_order: List of joint names in expected order
            
        Returns:
            3D numpy array of shape (frames, joints, coordinates)
        """
        try:
            sequence = np.zeros((len(df_kinect), len(joint_order), 3))
            
            for i, joint in enumerate(joint_order):
                sequence[:, i, 0] = df_kinect[f'{joint}_x'].values
                sequence[:, i, 1] = df_kinect[f'{joint}_y'].values
                sequence[:, i, 2] = df_kinect[f'{joint}_z'].values
            
            return sequence
            
        except KeyError as e:
            logger.error(f"Missing joint data in kinect dataframe: {e}")
            raise HTTPException(status_code=400, detail=f"Missing joint data: {e}")
    
    def standardize_sequence_length(self, sequence: np.ndarray) -> np.ndarray:
        """
        Standardize sequence to fixed length using interpolation or padding
        
        Args:
            sequence: Input sequence of shape (frames, joints, coordinates)
            
        Returns:
            Standardized sequence of shape (sequence_length, joints, coordinates)
        """
        current_length = len(sequence)
        
        if current_length > self.sequence_length:
            # Downsample using linear interpolation
            indices = np.linspace(0, current_length - 1, self.sequence_length, dtype=int)
            return sequence[indices]
        elif current_length < self.sequence_length:
            # Pad with zeros
            padded = np.zeros((self.sequence_length, sequence.shape[1], sequence.shape[2]))
            padded[:current_length] = sequence
            return padded
        else:
            return sequence
    
    def predict_performance_score_from_features(
        self, 
        performance_features: np.ndarray
    ) -> Dict[str, Any]:
        """
        Predict performance score from pre-extracted features (consistent orchestrator pattern)
        
        Args:
            performance_features: Pre-extracted features of shape (frames, 57)
            
        Returns:
            Dictionary containing score and metadata
        """
        try:
            logger.info("Starting performance score prediction from features")
            
            # Flatten features for scaling
            features_flat = performance_features.reshape(1, -1)  # Shape: (1, sequence_length * num_features)
            
            # Apply feature scaling
            features_scaled = self.scaler.transform(features_flat)
            
            # Reshape back to (1, sequence_length, num_features) for model
            original_shape = performance_features.shape
            features_final = features_scaled.reshape(1, original_shape[0], original_shape[1])
            
            # Predict score
            score_prediction = self.model.predict(features_final, verbose=0)
            
            # Extract scalar score (assuming model outputs single value)
            if isinstance(score_prediction, np.ndarray):
                score = float(score_prediction[0][0] if score_prediction.ndim > 1 else score_prediction[0])
            else:
                score = float(score_prediction)
            
            logger.info(f"Performance score predicted: {score:.3f}")
            
            return {
                "score": score,
                "frames_processed": len(performance_features),
                "success": True
            }
            
        except Exception as e:
            logger.error(f"Error predicting performance score from features: {e}", exc_info=True)
            raise HTTPException(
                status_code=500,
                detail=f"Performance scoring failed: {str(e)}"
            )
    
    def predict_performance_score(
        self, 
        df_kinect_with_features: pd.DataFrame,
        feature_engineering_service
    ) -> Dict[str, Any]:
        """
        Predict performance score for the squat sequence (legacy method - kept for backward compatibility)
        
        Args:
            df_kinect_with_features: DataFrame with 3D kinect data and features
            feature_engineering_service: Service for feature engineering
            
        Returns:
            Dictionary containing score and metadata
        """
        try:
            logger.info("Starting performance score prediction")
            
            # Convert kinect data to 3D sequence
            sequence = self.convert_kinect_to_sequence(
                df_kinect_with_features, 
                feature_engineering_service.JOINT_ORDER
            )
            
            # Standardize sequence length
            sequence_std = self.standardize_sequence_length(sequence)
            
            logger.info(f"Sequence standardized: {len(df_kinect_with_features)} -> {len(sequence_std)} frames")
            
            # Extract complex features (raw + engineered)
            features = feature_engineering_service.extract_performance_features(sequence_std)
            
            # Use the new method for consistency
            return self.predict_performance_score_from_features(features)
            
        except HTTPException:
            # Re-raise HTTP exceptions
            raise
        except Exception as e:
            logger.error(f"Error predicting performance score: {e}", exc_info=True)
            raise HTTPException(
                status_code=500,
                detail=f"Performance scoring failed: {str(e)}"
            )