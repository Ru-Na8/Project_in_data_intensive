import unittest
from unittest.mock import patch, Mock, AsyncMock, mock_open
import asyncio
import tempfile
import shutil
from pathlib import Path
import pandas as pd
import csv
from datetime import datetime

from services.KeypointStorageService import KeypointStorageService


class TestKeypointStorageService(unittest.TestCase):
    def setUp(self):
        """Set up test environment before each test"""
        # Create a temporary directory for testing
        self.temp_dir = tempfile.mkdtemp()
        self.storage_service = KeypointStorageService(storage_path=self.temp_dir)
        
        # Sample keypoint data for testing
        self.sample_keypoint_data = {
            'FrameNo': 1,
            'nose_x': 0.5, 'nose_y': 0.6, 'nose_score': 0.9,
            'left_eye_x': 0.45, 'left_eye_y': 0.55, 'left_eye_score': 0.85,
            'right_eye_x': 0.55, 'right_eye_y': 0.55, 'right_eye_score': 0.87,
            'left_ear_x': 0.4, 'left_ear_y': 0.58, 'left_ear_score': 0.7,
            'right_ear_x': 0.6, 'right_ear_y': 0.58, 'right_ear_score': 0.71,
            'left_shoulder_x': 0.3, 'left_shoulder_y': 0.7, 'left_shoulder_score': 0.92,
            'right_shoulder_x': 0.7, 'right_shoulder_y': 0.7, 'right_shoulder_score': 0.93,
            'left_elbow_x': 0.2, 'left_elbow_y': 0.8, 'left_elbow_score': 0.88,
            'right_elbow_x': 0.8, 'right_elbow_y': 0.8, 'right_elbow_score': 0.89,
            'left_wrist_x': 0.15, 'left_wrist_y': 0.9, 'left_wrist_score': 0.83,
            'right_wrist_x': 0.85, 'right_wrist_y': 0.9, 'right_wrist_score': 0.84,
            'left_hip_x': 0.4, 'left_hip_y': 1.0, 'left_hip_score': 0.91,
            'right_hip_x': 0.6, 'right_hip_y': 1.0, 'right_hip_score': 0.92,
            'left_knee_x': 0.35, 'left_knee_y': 1.3, 'left_knee_score': 0.86,
            'right_knee_x': 0.65, 'right_knee_y': 1.3, 'right_knee_score': 0.87,
            'left_ankle_x': 0.38, 'left_ankle_y': 1.6, 'left_ankle_score': 0.79,
            'right_ankle_x': 0.62, 'right_ankle_y': 1.6, 'right_ankle_score': 0.81
        }
    
    def tearDown(self):
        """Clean up after each test"""
        shutil.rmtree(self.temp_dir)
    
    def test_initialization(self):
        """Test service initialization"""
        # Check that storage paths are created
        self.assertTrue(self.storage_service.storage_path.exists())
        self.assertTrue(self.storage_service.kinect_path.exists())
        
        # Check keypoint fields are defined
        self.assertEqual(len(self.storage_service.KEYPOINT_FIELDS), 17)
        self.assertIn('nose', self.storage_service.KEYPOINT_FIELDS)
        self.assertIn('left_ankle', self.storage_service.KEYPOINT_FIELDS)
    
    def test_ensure_csv_headers(self):
        """Test CSV header creation"""
        test_file = Path(self.temp_dir) / "test_headers.csv"
        self.storage_service._ensure_csv_headers(test_file)
        
        # Check file exists and has correct headers
        self.assertTrue(test_file.exists())
        
        with open(test_file, 'r') as f:
            reader = csv.reader(f)
            headers = next(reader)
        
        # Should have FrameNo + 17 keypoints * 3 coordinates each = 52 columns
        self.assertEqual(len(headers), 52)
        self.assertEqual(headers[0], 'FrameNo')
        self.assertIn('nose_x', headers)
        self.assertIn('nose_y', headers)
        self.assertIn('nose_score', headers)
    
    def test_save_keypoints_new_session(self):
        """Test saving keypoints for a new session"""
        session_id = "test_session_123"
        
        # Run the async method
        result = asyncio.run(self.storage_service.save_keypoints(session_id, self.sample_keypoint_data))
        
        # Check return value
        self.assertEqual(result, {'saved_rows': 1})
        
        # Check file was created
        files = list(Path(self.temp_dir).glob(f"*_{session_id}.csv"))
        self.assertEqual(len(files), 1)
        
        # Check file content
        csv_file = files[0]
        df = pd.read_csv(csv_file)
        self.assertEqual(len(df), 1)
        self.assertEqual(df.iloc[0]['FrameNo'], 1)
        self.assertAlmostEqual(df.iloc[0]['nose_x'], 0.5, places=5)
    
    def test_save_keypoints_existing_session(self):
        """Test saving keypoints to existing session file"""
        session_id = "test_session_456"
        
        # Save first frame
        asyncio.run(self.storage_service.save_keypoints(session_id, self.sample_keypoint_data))
        
        # Save second frame
        second_frame_data = self.sample_keypoint_data.copy()
        second_frame_data['FrameNo'] = 2
        second_frame_data['nose_x'] = 0.6
        
        result = asyncio.run(self.storage_service.save_keypoints(session_id, second_frame_data))
        
        # Check return value
        self.assertEqual(result, {'saved_rows': 1})
        
        # Check file has two rows
        files = list(Path(self.temp_dir).glob(f"*_{session_id}.csv"))
        csv_file = files[0]
        df = pd.read_csv(csv_file)
        self.assertEqual(len(df), 2)
        self.assertEqual(df.iloc[1]['FrameNo'], 2)
        self.assertAlmostEqual(df.iloc[1]['nose_x'], 0.6, places=5)
    
    def test_save_keypoints_exception_handling(self):
        """Test exception handling during keypoint saving"""
        session_id = "test_session_error"
        
        # Create invalid data (missing required field)
        invalid_data = {'FrameNo': 1, 'nose_x': 0.5}  # Missing other required fields
        
        # Should raise an exception
        with self.assertRaises(Exception):
            asyncio.run(self.storage_service.save_keypoints(session_id, invalid_data))
    
    def test_load_keypoints_success(self):
        """Test successful keypoint loading"""
        session_id = "test_session_load"
        
        # First save some data
        asyncio.run(self.storage_service.save_keypoints(session_id, self.sample_keypoint_data))
        
        # Load the data
        df = self.storage_service.load_keypoints(session_id)
        
        # Verify the data
        self.assertIsInstance(df, pd.DataFrame)
        self.assertEqual(len(df), 1)
        self.assertEqual(df.iloc[0]['FrameNo'], 1)
        self.assertAlmostEqual(df.iloc[0]['nose_x'], 0.5, places=5)
    
    def test_load_keypoints_session_not_found(self):
        """Test loading keypoints for non-existent session"""
        session_id = "nonexistent_session"
        
        with self.assertRaises(FileNotFoundError) as context:
            self.storage_service.load_keypoints(session_id)
        
        self.assertIn("No data found for session", str(context.exception))
    
    def test_save_kinect_data(self):
        """Test saving Kinect 3D coordinate data"""
        session_id = "test_kinect_session"
        
        # Create sample 3D coordinate data
        kinect_data = pd.DataFrame({
            'FrameNo': [1, 2, 3],
            'nose_x': [0.1, 0.2, 0.3],
            'nose_y': [0.4, 0.5, 0.6],
            'nose_z': [0.7, 0.8, 0.9],
            'left_shoulder_x': [0.2, 0.3, 0.4],
            'left_shoulder_y': [0.5, 0.6, 0.7],
            'left_shoulder_z': [0.8, 0.9, 1.0]
        })
        
        # Save the data
        saved_path = self.storage_service.save_kinect_data(session_id, kinect_data)
        
        # Verify the file was saved
        self.assertTrue(saved_path.exists())
        self.assertEqual(saved_path.name, f"kinect_{session_id}.csv")
        
        # Verify the content
        loaded_df = pd.read_csv(saved_path)
        pd.testing.assert_frame_equal(loaded_df, kinect_data)
    
    @patch('services.KeypointStorageService.datetime')
    def test_filename_generation(self, mock_datetime):
        """Test that filenames are generated correctly with timestamps"""
        # Mock datetime to return a predictable timestamp
        mock_datetime.now.return_value.strftime.return_value = "20250609_143000"
        
        session_id = "test_timestamp_session"
        
        # Save keypoints
        asyncio.run(self.storage_service.save_keypoints(session_id, self.sample_keypoint_data))
        
        # Check that the file was created with the expected name pattern
        files = list(Path(self.temp_dir).glob(f"*_{session_id}.csv"))
        self.assertEqual(len(files), 1)
        
        filename = files[0].name
        self.assertTrue(filename.startswith("keypoints_20250609_143000"))
        self.assertTrue(filename.endswith(f"_{session_id}.csv"))


if __name__ == '__main__':
    unittest.main()
