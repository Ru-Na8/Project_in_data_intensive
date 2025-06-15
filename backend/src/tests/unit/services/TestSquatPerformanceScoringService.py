import unittest
from unittest.mock import patch, Mock, MagicMock
import pandas as pd
import numpy as np
import sys
import os

# Add the backend src directory to the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..'))

from services.SquatPerformanceScoringService import SquatPerformanceScoringService


class TestSquatPerformanceScoringService(unittest.TestCase):
    def setUp(self):
        """Set up test environment before each test"""
        # Create sample data
        self.sample_kinect_data = pd.DataFrame({
            'FrameNo': list(range(10)),
            'nose_x': np.random.uniform(-0.1, 0.1, 10),
            'nose_y': np.random.uniform(-0.1, 0.1, 10),
            'nose_z': np.random.uniform(0.8, 1.2, 10),
            'left_shoulder_x': np.random.uniform(-0.3, -0.1, 10),
            'left_shoulder_y': np.random.uniform(-0.1, 0.1, 10),
            'left_shoulder_z': np.random.uniform(0.7, 1.1, 10),
            'right_shoulder_x': np.random.uniform(0.1, 0.3, 10),
            'right_shoulder_y': np.random.uniform(-0.1, 0.1, 10),
            'right_shoulder_z': np.random.uniform(0.7, 1.1, 10),
            'left_hip_x': np.random.uniform(-0.2, 0.0, 10),
            'left_hip_y': np.random.uniform(0.2, 0.4, 10),
            'left_hip_z': np.random.uniform(0.5, 0.9, 10),
            'right_hip_x': np.random.uniform(0.0, 0.2, 10),
            'right_hip_y': np.random.uniform(0.2, 0.4, 10),
            'right_hip_z': np.random.uniform(0.5, 0.9, 10),
            'left_knee_x': np.random.uniform(-0.2, 0.0, 10),
            'left_knee_y': np.random.uniform(0.4, 0.6, 10),
            'left_knee_z': np.random.uniform(0.3, 0.7, 10),
            'right_knee_x': np.random.uniform(0.0, 0.2, 10),
            'right_knee_y': np.random.uniform(0.4, 0.6, 10),
            'right_knee_z': np.random.uniform(0.3, 0.7, 10),
            'left_ankle_x': np.random.uniform(-0.2, 0.0, 10),
            'left_ankle_y': np.random.uniform(0.6, 0.8, 10),
            'left_ankle_z': np.random.uniform(0.1, 0.5, 10),
            'right_ankle_x': np.random.uniform(0.0, 0.2, 10),
            'right_ankle_y': np.random.uniform(0.6, 0.8, 10),
            'right_ankle_z': np.random.uniform(0.1, 0.5, 10)
        })

        # Mock objects
        self.mock_model = Mock()
        self.mock_scaler = Mock()
        self.mock_model.predict.return_value = np.array([[0.85]])
        self.mock_scaler.transform.return_value = np.random.random((1, 100))

    @patch('services.SquatPerformanceScoringService.mlflow.set_tracking_uri')
    @patch('services.SquatPerformanceScoringService.mlflow.sklearn.load_model')
    @patch('services.SquatPerformanceScoringService.joblib.load')
    def test_model_load_failure(self, mock_joblib_load, mock_mlflow_load, mock_set_uri):
        """Test initialization failure when model loading fails"""
        from fastapi import HTTPException
        
        mock_mlflow_load.side_effect = Exception("Model load failed")
        mock_joblib_load.return_value = self.mock_scaler
        
        with self.assertRaises(HTTPException) as context:
            SquatPerformanceScoringService(
                model_uri="models:/performance-model/1",
                scaler_path="/path/to/scaler.pkl",
                mlflow_uri="http://localhost:5000"
            )
        
        self.assertEqual(context.exception.status_code, 500)
        self.assertIn("Failed to load scoring model", context.exception.detail)


if __name__ == '__main__':
    unittest.main()
