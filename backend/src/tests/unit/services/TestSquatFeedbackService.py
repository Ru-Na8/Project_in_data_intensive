import unittest
from unittest.mock import patch, Mock, MagicMock
import pandas as pd
import numpy as np
import sys
import os

# Add the backend src directory to the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..'))

from services.SquatFeedbackService import SquatFeedbackService, FeedbackItem


class TestSquatFeedbackService(unittest.TestCase):
    def setUp(self):
        """Set up test environment before each test"""
        self.service = SquatFeedbackService()
        
        # Create sample DataFrame with squat analysis features
        self.sample_pose_data = pd.DataFrame({
            'FrameNo': [1, 2, 3, 4, 5],
            'torso_angle': [20.0, 25.0, 35.0, 30.0, 22.0],
            'avg_knee_angle': [120.0, 100.0, 85.0, 95.0, 115.0],
            'normalized_squat_depth': [0.2, 0.5, 0.8, 0.6, 0.3],
            'left_heel_lift': [0.01, 0.03, 0.06, 0.04, 0.02],
            'right_heel_lift': [0.02, 0.04, 0.07, 0.05, 0.03],
            'knee_caving_severity': [0.02, 0.04, 0.09, 0.06, 0.03],
            'balance_instability': [0.05, 0.08, 0.12, 0.09, 0.06]
        })
    
    def test_initialization(self):
        """Test service initialization"""
        # Check that thresholds are properly set
        self.assertIsInstance(self.service.thresholds, dict)
        
        # Check key thresholds exist
        self.assertIn('forward_lean_critical', self.service.thresholds)
        self.assertIn('heel_lift_warning', self.service.thresholds)
        self.assertIn('depth_target', self.service.thresholds)
        self.assertIn('knee_caving_critical', self.service.thresholds)
        self.assertIn('instability_warning', self.service.thresholds)
        
        # Check threshold values are reasonable
        self.assertEqual(self.service.thresholds['forward_lean_critical'], 45)
        self.assertEqual(self.service.thresholds['depth_target'], 90)
    
    def test_analyze_forward_lean_critical(self):
        """Test forward lean analysis with critical angle"""
        # Create data with critical forward lean
        df_critical = self.sample_pose_data.copy()
        df_critical['torso_angle'] = [50.0, 52.0, 48.0, 49.0, 51.0]  # All above critical threshold
        
        feedback = self.service._analyze_forward_lean(df_critical)
        
        # Should return critical feedback
        self.assertEqual(len(feedback), 1)
        self.assertEqual(feedback[0].category, "forward_lean")
        self.assertEqual(feedback[0].severity, "critical")
        self.assertIn("Leaning too far forward", feedback[0].message)
        self.assertGreater(feedback[0].metric_value, 45)
    
    def test_analyze_forward_lean_warning(self):
        """Test forward lean analysis with warning level angle"""
        # Create data with warning level forward lean
        df_warning = self.sample_pose_data.copy()
        df_warning['torso_angle'] = [35.0, 37.0, 32.0, 34.0, 36.0]  # Above warning, below critical
        
        feedback = self.service._analyze_forward_lean(df_warning)
        
        # Should return warning feedback
        self.assertEqual(len(feedback), 1)
        self.assertEqual(feedback[0].category, "forward_lean")
        self.assertEqual(feedback[0].severity, "warning")
        self.assertIn("Moderate forward lean", feedback[0].message)
        self.assertGreater(feedback[0].metric_value, 30)
        self.assertLess(feedback[0].metric_value, 45)
    
    def test_analyze_forward_lean_good(self):
        """Test forward lean analysis with good posture"""
        # Create data with good forward lean
        df_good = self.sample_pose_data.copy()
        df_good['torso_angle'] = [20.0, 22.0, 18.0, 21.0, 19.0]  # All below warning threshold
        
        feedback = self.service._analyze_forward_lean(df_good)
        
        # Should return no feedback
        self.assertEqual(len(feedback), 0)
    
    def test_analyze_forward_lean_no_torso_angle(self):
        """Test forward lean analysis when torso_angle column is missing"""
        df_no_torso = self.sample_pose_data.drop('torso_angle', axis=1)
        
        feedback = self.service._analyze_forward_lean(df_no_torso)
        
        # Should return no feedback when column is missing
        self.assertEqual(len(feedback), 0)
    
    def test_analyze_raised_heels_critical(self):
        """Test heel lift analysis with critical lifting"""
        # Create data with critical heel lifting
        df_critical = self.sample_pose_data.copy()
        df_critical['left_heel_lift'] = [0.06, 0.07, 0.08, 0.07, 0.06]  # Above critical threshold
        df_critical['right_heel_lift'] = [0.05, 0.06, 0.07, 0.06, 0.05]
        
        feedback = self.service._analyze_raised_heels(df_critical)
        
        # Should return critical feedback
        self.assertGreaterEqual(len(feedback), 1)
        critical_feedback = [f for f in feedback if f.severity == "critical"]
        self.assertGreater(len(critical_feedback), 0)
        self.assertEqual(critical_feedback[0].category, "raised_heels")
        self.assertIn("heel", critical_feedback[0].message.lower())
    
    def test_analyze_raised_heels_no_columns(self):
        """Test heel lift analysis when heel columns are missing"""
        df_no_heels = self.sample_pose_data.drop(['left_heel_lift', 'right_heel_lift'], axis=1)
        
        feedback = self.service._analyze_raised_heels(df_no_heels)
        
        # Should return no feedback when columns are missing
        self.assertEqual(len(feedback), 0)
    
    def test_analyze_squat_depth_good(self):
        """Test squat depth analysis with good depth"""
        # Create data with good squat depth (low knee angles)
        df_good = self.sample_pose_data.copy()
        df_good['avg_knee_angle'] = [85.0, 80.0, 75.0, 82.0, 88.0]  # All below target
        
        feedback = self.service._analyze_squat_depth(df_good)
        
        # Should return no depth-related feedback
        depth_feedback = [f for f in feedback if f.category == "squat_depth"]
        self.assertEqual(len(depth_feedback), 0)
    
    def test_feedback_item_dataclass(self):
        """Test FeedbackItem dataclass functionality"""
        feedback_item = FeedbackItem(
            category="test_category",
            severity="warning",
            message="Test message",
            metric_value=25.5,
            threshold=30.0
        )
        
        # Check attributes
        self.assertEqual(feedback_item.category, "test_category")
        self.assertEqual(feedback_item.severity, "warning")
        self.assertEqual(feedback_item.message, "Test message")
        self.assertEqual(feedback_item.metric_value, 25.5)
        self.assertEqual(feedback_item.threshold, 30.0)


if __name__ == '__main__':
    unittest.main()
