import unittest
from unittest.mock import patch, Mock
import pandas as pd
import numpy as np
import sys
import os

# Add the backend src directory to the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..'))

from services.FeatureEngineeringService import FeatureEngineeringService


class TestFeatureEngineeringService(unittest.TestCase):
    def setUp(self):
        """Set up test environment before each test"""
        self.service = FeatureEngineeringService()
        
        # Create sample pose data
        self.sample_pose_data = pd.DataFrame({
            'FrameNo': [1, 2, 3, 4, 5],
            'nose_x': [0.5, 0.51, 0.49, 0.52, 0.48],
            'nose_y': [0.3, 0.31, 0.29, 0.32, 0.28],
            'left_shoulder_x': [0.3, 0.31, 0.29, 0.32, 0.28],
            'left_shoulder_y': [0.5, 0.51, 0.49, 0.52, 0.48],
            'right_shoulder_x': [0.7, 0.69, 0.71, 0.68, 0.72],
            'right_shoulder_y': [0.5, 0.51, 0.49, 0.52, 0.48],
            'left_hip_x': [0.35, 0.36, 0.34, 0.37, 0.33],
            'left_hip_y': [1.0, 1.01, 0.99, 1.02, 0.98],
            'right_hip_x': [0.65, 0.64, 0.66, 0.63, 0.67],
            'right_hip_y': [1.0, 1.01, 0.99, 1.02, 0.98],
            'left_knee_x': [0.32, 0.33, 0.31, 0.34, 0.30],
            'left_knee_y': [1.3, 1.31, 1.29, 1.32, 1.28],
            'right_knee_x': [0.68, 0.67, 0.69, 0.66, 0.70],
            'right_knee_y': [1.3, 1.31, 1.29, 1.32, 1.28],
            'left_ankle_x': [0.30, 0.31, 0.29, 0.32, 0.28],
            'left_ankle_y': [1.6, 1.61, 1.59, 1.62, 1.58],
            'right_ankle_x': [0.70, 0.69, 0.71, 0.68, 0.72],
            'right_ankle_y': [1.6, 1.61, 1.59, 1.62, 1.58]
        })

    def test_initialization(self):
        """Test service initialization"""
        service = FeatureEngineeringService()
        self.assertIsInstance(service, FeatureEngineeringService)
    
    def test_calculate_angle(self):
        """Test angle calculation between three joints"""
        # Test simple 90-degree angle
        p1 = np.array([0, 0])  # Point A
        p2 = np.array([1, 0])  # Point B (vertex)
        p3 = np.array([1, 1])  # Point C
        
        angle = self.service.calculate_angle(p1, p2, p3)
        
        # Should be 90 degrees
        self.assertAlmostEqual(angle, 90.0, places=1)
    
    def test_division_by_zero_protection(self):
        """Test protection against division by zero"""
        # Test with identical points (would cause division by zero)
        p1 = np.array([1, 1])
        p2 = np.array([1, 1])
        p3 = np.array([1, 1])
        
        angle = self.service.calculate_angle(p1, p2, p3)
        
        # Should return 0 or handle gracefully
        self.assertIsInstance(angle, (int, float))
        self.assertFalse(np.isnan(angle))
        self.assertFalse(np.isinf(angle))
    
    def test_edge_cases_missing_columns(self):
        """Test handling of missing required columns"""
        incomplete_df = pd.DataFrame({
            'FrameNo': [1, 2, 3],
            'nose_x': [0.5, 0.51, 0.49]
            # Missing other required columns
        })
        
        # Should handle missing columns gracefully or raise appropriate error
        try:
            result = self.service.prepare_for_2d_to_3d(incomplete_df)
            # If it succeeds, it should return a DataFrame
            self.assertIsInstance(result, pd.DataFrame)
        except (KeyError, ValueError):
            # Or it might raise an error, which is also acceptable
            pass


if __name__ == '__main__':
    unittest.main()
