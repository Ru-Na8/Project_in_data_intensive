import logging
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
from typing import Dict, Any, Optional, Tuple
import mlflow
import mlflow.keras
from fastapi import HTTPException

logger = logging.getLogger(__name__)

# Suppress TensorFlow warnings
tf.compat.v1.logging.set_verbosity(tf.compat.v1.logging.ERROR)


class SquatFormClassificationService:
    """Service for classifying squat form quality using 3D skeleton data"""
    
    # Constants from training
    NUM_FRAMES = 10
    NUM_JOINTS = 13
    NUM_DIMS = 3
    MIN_SEQUENCE_LENGTH = 3
    
    def __init__(
        self, 
        model_uri: str, 
        scaler_path: str, 
        mlflow_uri: str,
        classification_threshold: float = 0.90
    ):
        """
        Initialize the squat form classification service.
        
        Args:
            model_uri: MLflow model URI for the form classifier
            scaler_path: Path to the scaler pickle file
            mlflow_uri: MLflow tracking URI
            classification_threshold: Threshold for good/bad classification
        """
        self.model_uri = model_uri
        self.scaler_path = scaler_path
        self.mlflow_uri = mlflow_uri
        self.classification_threshold = classification_threshold
        
        self.model = None
        self.scaler = None
        
        self._load_model_and_scaler()
        logger.info("SquatFormClassificationService initialized successfully")
    
    def _load_model_and_scaler(self):
        """Load the CNN model from MLflow and scaler from pickle file"""
        try:
            # Set MLflow tracking URI
            mlflow.set_tracking_uri(self.mlflow_uri)
            
            # Load model from MLflow
            logger.info(f"Loading form classification model from {self.model_uri}")
            self.model = mlflow.keras.load_model(self.model_uri)
            logger.info("Form classification model loaded successfully from MLflow")
            
            # Load scaler from pickle file
            logger.info(f"Loading scaler from {self.scaler_path}")
            self.scaler = joblib.load(self.scaler_path)
            logger.info("Scaler loaded successfully")
            
        except Exception as e:
            logger.error(f"Failed to load model or scaler: {e}", exc_info=True)
            raise HTTPException(
                status_code=500, 
                detail=f"Failed to initialize form classification model: {str(e)}"
            )
    
    def standardize_sequence(self, df: pd.DataFrame) -> Optional[pd.DataFrame]:
        """
        Extract a fixed number of frames from the sequence using equidistant sampling.
        
        Args:
            df: Input dataframe with kinect 3D data
            
        Returns:
            Standardized dataframe with exactly NUM_FRAMES rows, or None if too short
        """
        if len(df) < self.MIN_SEQUENCE_LENGTH:
            logger.warning(f"Sequence too short: {len(df)} frames (minimum: {self.MIN_SEQUENCE_LENGTH})")
            return None
        
        # Select equidistant frames
        if len(df) <= self.NUM_FRAMES:
            # If we have fewer frames than requested, duplicate some frames
            indices = np.linspace(0, len(df) - 1, num=self.NUM_FRAMES, dtype=int)
        else:
            # Select equidistant frames from the full sequence
            indices = np.linspace(0, len(df) - 1, num=self.NUM_FRAMES, dtype=int)
        
        # Extract the selected frames
        selected_frames = df.iloc[indices].reset_index(drop=True)
        
        logger.debug(f"Standardized sequence from {len(df)} to {len(selected_frames)} frames")
        return selected_frames
    
    def preprocess_for_prediction(self, df_kinect: pd.DataFrame) -> Optional[np.ndarray]:
        """
        Preprocess kinect dataframe for model prediction.
        
        Args:
            df_kinect: Dataframe with 3D kinect data (with engineered features)
            
        Returns:
            Preprocessed numpy array ready for model prediction, or None if preprocessing fails
        """
        try:
            # Standardize sequence length
            standardized_seq = self.standardize_sequence(df_kinect)
            
            if standardized_seq is None:
                return None
            
            # Extract feature columns (exclude metadata columns)
            exclude_cols = ['FrameNo', 'video_id'] 
            feature_columns = [col for col in standardized_seq.columns if col not in exclude_cols]
            
            # Convert to numpy array
            X = standardized_seq[feature_columns].values
            
            # Reshape to add batch dimension: (1, frames, features)
            X = X.reshape(1, X.shape[0], X.shape[1])
            
            logger.debug(f"Preprocessed data shape: {X.shape}")
            logger.debug(f"Feature columns used: {len(feature_columns)}")
            
            return X
            
        except Exception as e:
            logger.error(f"Error in preprocessing for prediction: {e}", exc_info=True)
            return None
    
    def predict_form_quality(
        self, 
        df_kinect_with_features: pd.DataFrame
    ) -> Dict[str, Any]:
        """
        Predict squat form quality from 3D kinect data with engineered features.
        
        Args:
            df_kinect_with_features: Dataframe with 3D kinect data including engineered features
            
        Returns:
            Dictionary containing classification result and metadata
        """
        try:
            # Check if models are loaded
            if self.model is None or self.scaler is None:
                raise HTTPException(
                    status_code=500, 
                    detail="Form classification model or scaler not loaded"
                )
            
            # Preprocess the data
            X_preprocessed = self.preprocess_for_prediction(df_kinect_with_features)
            
            # Handle short sequences immediately
            if X_preprocessed is None:
                logger.info(f"Short sequence detected ({len(df_kinect_with_features)} frames), classifying as 'bad'")
                return {
                    "classification": "bad",
                    "reason": f"Sequence too short ({len(df_kinect_with_features)} frames, minimum: {self.MIN_SEQUENCE_LENGTH})",
                    "frames_analyzed": len(df_kinect_with_features),
                    "confidence": None
                }
            
            # Apply scaling
            n_samples, n_frames, n_features = X_preprocessed.shape
            X_reshaped = X_preprocessed.reshape(n_samples, n_frames * n_features)
            X_scaled = self.scaler.transform(X_reshaped)
            X_scaled = X_scaled.reshape(n_samples, n_frames, n_features)
            
            # Make prediction
            probability = self.model.predict(X_scaled, verbose=0)[0][0]
            
            # Apply threshold for classification
            prediction = int(probability >= self.classification_threshold)
            classification = "good" if prediction == 1 else "bad"
            
            # Calculate confidence for logging
            if prediction == 1:  # Predicted GOOD
                confidence = probability * 100  
            else:  # Predicted BAD
                confidence = (1 - probability) * 100  
            
            # Log detailed results
            logger.info(
                f"Form classification result: {classification} "
                f"(probability: {probability:.4f}, confidence: {confidence:.1f}%, "
                f"threshold: {self.classification_threshold}, frames: {self.NUM_FRAMES})"
            )
            
            return {
                "classification": classification,
                "frames_analyzed": self.NUM_FRAMES,
                "confidence": confidence  
            }
            
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"Error in form quality prediction: {e}", exc_info=True)
            raise HTTPException(
                status_code=500, 
                detail=f"Form classification failed: {str(e)}"
            )
    
    def is_model_loaded(self) -> bool:
        """Check if model and scaler are properly loaded"""
        return self.model is not None and self.scaler is not None