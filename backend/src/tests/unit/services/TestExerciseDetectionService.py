import unittest
from unittest.mock import patch, Mock, MagicMock
import pandas as pd
import numpy as np
import sys
import os

# Add the backend src directory to the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..'))

from services.ExerciseDetectionService import ExerciseDetectionService


class TestExerciseDetectionService(unittest.TestCase):
    def setUp(self):
        """Set up test environment before each test"""
        # Create sample pose data
        self.sample_pose_data = pd.DataFrame({
            'FrameNo': list(range(100)),  # 100 frames
            'nose_x': np.random.uniform(0.4, 0.6, 100),
            'nose_y': np.random.uniform(0.2, 0.4, 100),
            'left_shoulder_x': np.random.uniform(0.2, 0.4, 100),
            'left_shoulder_y': np.random.uniform(0.4, 0.6, 100),
            'right_shoulder_x': np.random.uniform(0.6, 0.8, 100),
            'right_shoulder_y': np.random.uniform(0.4, 0.6, 100),
            'left_hip_x': np.random.uniform(0.25, 0.45, 100),
            'left_hip_y': np.random.uniform(0.8, 1.0, 100),
            'right_hip_x': np.random.uniform(0.55, 0.75, 100),
            'right_hip_y': np.random.uniform(0.8, 1.0, 100),
            'left_knee_x': np.random.uniform(0.2, 0.4, 100),
            'left_knee_y': np.random.uniform(1.0, 1.2, 100),
            'right_knee_x': np.random.uniform(0.6, 0.8, 100),
            'right_knee_y': np.random.uniform(1.0, 1.2, 100),
            'left_ankle_x': np.random.uniform(0.2, 0.4, 100),
            'left_ankle_y': np.random.uniform(1.4, 1.6, 100),
            'right_ankle_x': np.random.uniform(0.6, 0.8, 100),
            'right_ankle_y': np.random.uniform(1.4, 1.6, 100)
        })

    def test_initialization_success(self):
        """Test successful service initialization"""
        service = ExerciseDetectionService(
            window_size=20,
            step_size=5,
            min_exercise_duration=30,
            merge_gap_threshold=10
        )
        
        # Verify initialization
        self.assertEqual(service.window_size, 20)
        self.assertEqual(service.step_size, 5)
        self.assertEqual(service.min_exercise_duration, 30)
        self.assertEqual(service.merge_gap_threshold, 10)

    def test_initialization_default_parameters(self):
        """Test initialization with default parameters"""
        service = ExerciseDetectionService()
        
        # Should use default values
        self.assertEqual(service.window_size, 30)
        self.assertEqual(service.step_size, 10)
        self.assertEqual(service.min_exercise_duration, 60)
        self.assertEqual(service.merge_gap_threshold, 20)

    @patch('services.ExerciseDetectionService.os.path.exists')
    @patch('builtins.open', new_callable=MagicMock)
    def test_initialization_threshold_file_not_found(self, mock_open, mock_exists):
        """Test initialization when threshold file is not found"""
        mock_exists.return_value = False
        
        service = ExerciseDetectionService(threshold_file_path="/nonexistent/path.txt")
        
        # Should use default threshold
        self.assertEqual(service.detection_threshold, 0.5)

    def test_smoothing_parameters(self):
        """Test that smoothing parameters are correctly applied"""
        service = ExerciseDetectionService(
            smoothing_window=5,
            smoothing_polynomial=2
        )
        
        # Verify smoothing parameters
        self.assertEqual(service.smoothing_window, 5)
        self.assertEqual(service.smoothing_polynomial, 2)


if __name__ == '__main__':
    unittest.main()
