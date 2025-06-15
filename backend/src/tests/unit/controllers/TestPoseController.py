import unittest
from unittest.mock import patch, Mock, AsyncMock, call
import asyncio
from fastapi import APIRouter, HTTPException
import json

from controllers.PoseController import PoseController
from services.PoseOrchestratorService import PoseOrchestratorService
from schemas.pose import PoseDataCreate

class TestPoseController(unittest.TestCase):
   def setUp(self):
    """Set up test environment before each test"""
    # Create mock service
    self.mock_pose_orchestrator_service = Mock(spec=PoseOrchestratorService)
    
    # Mock async methods
    self.mock_pose_orchestrator_service.save_keypoints = AsyncMock()
    self.mock_pose_orchestrator_service.get_skeleton = AsyncMock()
    
    # Create a mock router
    self.mock_router = Mock()
    
    with patch('controllers.PoseController.APIRouter', return_value=self.mock_router):
        # Initialize controller with mocked dependencies
        self.controller = PoseController(self.mock_pose_orchestrator_service)
    
    def test_initialization(self):
        """Test controller initialization and route setup"""
        # Assert API Router was initialized with correct prefix
        self.assertEqual(self.controller.router, self.mock_router)
        
        # Assert that add_api_route was called twice (once for each endpoint)
        self.assertEqual(self.mock_router.add_api_route.call_count, 2)
        
        # Check first route - save_pose_keypoints
        save_route_call = self.mock_router.add_api_route.call_args_list[0]
        self.assertEqual(save_route_call[0][0], "/save-keypoints/{session_id}")
        self.assertEqual(save_route_call[0][1], self.controller.save_pose_keypoints)
        self.assertEqual(save_route_call[1]["methods"], ["POST"])
        
        # Check second route - generate_skeleton
        skeleton_route_call = self.mock_router.add_api_route.call_args_list[1]
        self.assertEqual(skeleton_route_call[0][0], "/generate-skeleton/{session_id}")
        self.assertEqual(skeleton_route_call[0][1], self.controller.generate_skeleton)
        self.assertEqual(skeleton_route_call[1]["methods"], ["GET"])
    
    def test_save_pose_keypoints_success(self):
        """Test successful keypoint saving"""
        # Arrange
        session_id = "test_session"
        # Create a complete pose data object with all required keypoints
        pose_data = PoseDataCreate(
            FrameNo=1,
            # Nose
            nose_x=0.5, nose_y=0.6, nose_score=0.9,
            # Eyes
            left_eye_x=0.45, left_eye_y=0.55, left_eye_score=0.85,
            right_eye_x=0.55, right_eye_y=0.55, right_eye_score=0.87,
            # Ears
            left_ear_x=0.4, left_ear_y=0.58, left_ear_score=0.7,
            right_ear_x=0.6, right_ear_y=0.58, right_ear_score=0.71,
            # Shoulders
            left_shoulder_x=0.3, left_shoulder_y=0.7, left_shoulder_score=0.92,
            right_shoulder_x=0.7, right_shoulder_y=0.7, right_shoulder_score=0.93,
            # Elbows
            left_elbow_x=0.2, left_elbow_y=0.8, left_elbow_score=0.88,
            right_elbow_x=0.8, right_elbow_y=0.8, right_elbow_score=0.89,
            # Wrists
            left_wrist_x=0.15, left_wrist_y=0.9, left_wrist_score=0.83,
            right_wrist_x=0.85, right_wrist_y=0.9, right_wrist_score=0.84,
            # Hips
            left_hip_x=0.4, left_hip_y=1.0, left_hip_score=0.91,
            right_hip_x=0.6, right_hip_y=1.0, right_hip_score=0.92,
            # Knees
            left_knee_x=0.35, left_knee_y=1.3, left_knee_score=0.86,
            right_knee_x=0.65, right_knee_y=1.3, right_knee_score=0.87,
            # Ankles
            left_ankle_x=0.38, left_ankle_y=1.6, left_ankle_score=0.79,
            right_ankle_x=0.62, right_ankle_y=1.6, right_ankle_score=0.81        )
        self.mock_pose_orchestrator_service.save_keypoints.return_value = {"saved_rows": 1}
        
        # Act
        result = asyncio.run(self.controller.save_pose_keypoints(session_id, pose_data))
        
        # Assert
        self.mock_pose_orchestrator_service.save_keypoints.assert_called_once_with(
            session_id, pose_data.model_dump()
        )
        self.assertEqual(result, {"status": "success", "saved_rows": 1})
    
    def test_save_pose_keypoints_http_exception(self):
        """Test handling of HTTP exceptions from service"""
        # Arrange
        session_id = "test_session"
        # Create minimal pose data - the full data isn't needed for this error test
        pose_data = PoseDataCreate(
            FrameNo=1,
            # Providing all required fields with minimal test values
            nose_x=0.5, nose_y=0.5, nose_score=0.5,
            left_eye_x=0.5, left_eye_y=0.5, left_eye_score=0.5,
            right_eye_x=0.5, right_eye_y=0.5, right_eye_score=0.5,
            left_ear_x=0.5, left_ear_y=0.5, left_ear_score=0.5,
            right_ear_x=0.5, right_ear_y=0.5, right_ear_score=0.5,
            left_shoulder_x=0.5, left_shoulder_y=0.5, left_shoulder_score=0.5,
            right_shoulder_x=0.5, right_shoulder_y=0.5, right_shoulder_score=0.5,
            left_elbow_x=0.5, left_elbow_y=0.5, left_elbow_score=0.5,
            right_elbow_x=0.5, right_elbow_y=0.5, right_elbow_score=0.5,
            left_wrist_x=0.5, left_wrist_y=0.5, left_wrist_score=0.5,
            right_wrist_x=0.5, right_wrist_y=0.5, right_wrist_score=0.5,
            left_hip_x=0.5, left_hip_y=0.5, left_hip_score=0.5,
            right_hip_x=0.5, right_hip_y=0.5, right_hip_score=0.5,
            left_knee_x=0.5, left_knee_y=0.5, left_knee_score=0.5,
            right_knee_x=0.5, right_knee_y=0.5, right_knee_score=0.5,
            left_ankle_x=0.5, left_ankle_y=0.5, left_ankle_score=0.5,
            right_ankle_x=0.5, right_ankle_y=0.5, right_ankle_score=0.5        )
        http_exception = HTTPException(status_code=400, detail="Bad request")
        self.mock_pose_orchestrator_service.save_keypoints.side_effect = http_exception
        
        # Act & Assert
        with self.assertRaises(HTTPException) as context:
            asyncio.run(self.controller.save_pose_keypoints(session_id, pose_data))
        
        # Verify the exact exception is propagated
        self.assertEqual(context.exception, http_exception)
    
    def test_save_pose_keypoints_general_exception(self):
        """Test handling of general exceptions"""
        # Arrange
        session_id = "test_session"
        # Create minimal pose data - the full data isn't needed for this error test
        pose_data = PoseDataCreate(
            FrameNo=1,
            # Providing all required fields with minimal test values
            nose_x=0.5, nose_y=0.5, nose_score=0.5,
            left_eye_x=0.5, left_eye_y=0.5, left_eye_score=0.5,
            right_eye_x=0.5, right_eye_y=0.5, right_eye_score=0.5,
            left_ear_x=0.5, left_ear_y=0.5, left_ear_score=0.5,
            right_ear_x=0.5, right_ear_y=0.5, right_ear_score=0.5,
            left_shoulder_x=0.5, left_shoulder_y=0.5, left_shoulder_score=0.5,
            right_shoulder_x=0.5, right_shoulder_y=0.5, right_shoulder_score=0.5,
            left_elbow_x=0.5, left_elbow_y=0.5, left_elbow_score=0.5,
            right_elbow_x=0.5, right_elbow_y=0.5, right_elbow_score=0.5,
            left_wrist_x=0.5, left_wrist_y=0.5, left_wrist_score=0.5,
            right_wrist_x=0.5, right_wrist_y=0.5, right_wrist_score=0.5,
            left_hip_x=0.5, left_hip_y=0.5, left_hip_score=0.5,
            right_hip_x=0.5, right_hip_y=0.5, right_hip_score=0.5,
            left_knee_x=0.5, left_knee_y=0.5, left_knee_score=0.5,
            right_knee_x=0.5, right_knee_y=0.5, right_knee_score=0.5,
            left_ankle_x=0.5, left_ankle_y=0.5, left_ankle_score=0.5,
            right_ankle_x=0.5, right_ankle_y=0.5, right_ankle_score=0.5        )
        self.mock_pose_orchestrator_service.save_keypoints.side_effect = Exception("Test error")
        
        # Act & Assert
        with self.assertRaises(HTTPException) as context:
            asyncio.run(self.controller.save_pose_keypoints(session_id, pose_data))
        
        # Verify a 500 status code is returned
        self.assertEqual(context.exception.status_code, 500)
        self.assertEqual(context.exception.detail, "Internal server error")
    
    def test_generate_skeleton_success(self):
        """Test successful skeleton generation"""        # Arrange
        session_id = "test_session"
        mock_skeleton = {
            "joint_order": ["head", "left_shoulder"],
            "skeleton": [[{"name": "head", "x": 0, "y": 0, "z": 0}]],
            "exercise_interval": {"start_frame": 1, "end_frame": 10}
        }
        self.mock_pose_orchestrator_service.get_skeleton.return_value = mock_skeleton
        
        # Act
        result = asyncio.run(self.controller.generate_skeleton(session_id))
        
        # Assert
        self.mock_pose_orchestrator_service.get_skeleton.assert_called_once_with(session_id)
        self.assertEqual(result, {"status": "success", **mock_skeleton})
    
    def test_generate_skeleton_http_exception(self):
        """Test handling of HTTP exceptions from service during skeleton generation"""        # Arrange
        session_id = "test_session"
        http_exception = HTTPException(status_code=404, detail="Session not found")
        self.mock_pose_orchestrator_service.get_skeleton.side_effect = http_exception
        
        # Act & Assert
        with self.assertRaises(HTTPException) as context:
            asyncio.run(self.controller.generate_skeleton(session_id))
        
        # Verify the exact exception is propagated
        self.assertEqual(context.exception, http_exception)
    
    def test_generate_skeleton_general_exception(self):
        """Test handling of general exceptions during skeleton generation"""        # Arrange
        session_id = "test_session"
        self.mock_pose_orchestrator_service.get_skeleton.side_effect = Exception("Internal error")
        
        # Act & Assert
        with self.assertRaises(HTTPException) as context:
            asyncio.run(self.controller.generate_skeleton(session_id))
        
        # Verify a 500 status code is returned
        self.assertEqual(context.exception.status_code, 500)
        self.assertEqual(context.exception.detail, "Internal server error")

   