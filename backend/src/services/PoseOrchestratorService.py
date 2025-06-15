import logging
import pandas as pd
from typing import Any, Dict
from fastapi import HTTPException

from services.KeypointStorageService import KeypointStorageService
from services.FeatureEngineeringService import FeatureEngineeringService
from services.ExerciseDetectionService import ExerciseDetectionService
from services.Pose2Dto3DService import Pose2Dto3DService
from services.SquatFormClassificationService import SquatFormClassificationService
from services.SquatPerformanceScoringService import SquatPerformanceScoringService
from services.SquatFeedbackService import SquatFeedbackService  # New import

logger = logging.getLogger(__name__)


class PoseOrchestratorService:
    """Orchestrator service that coordinates all pose-related services"""
    
    def __init__(
        self,
        keypoint_storage_service: KeypointStorageService,
        feature_engineering_service: FeatureEngineeringService,
        exercise_detection_service: ExerciseDetectionService,
        pose_2d_to_3d_service: Pose2Dto3DService,
        squat_form_classification_service: SquatFormClassificationService,
        squat_performance_scoring_service: SquatPerformanceScoringService,
        squat_feedback_service: SquatFeedbackService, 
        process_all_frames: bool = False
    ):
        self.keypoint_storage = keypoint_storage_service
        self.feature_engineering = feature_engineering_service
        self.exercise_detection = exercise_detection_service
        self.pose_2d_to_3d = pose_2d_to_3d_service
        self.squat_form_classification = squat_form_classification_service
        self.squat_performance_scoring = squat_performance_scoring_service
        self.squat_feedback = squat_feedback_service 
        self.process_all_frames = process_all_frames
        
        logger.info("Initialized PoseOrchestratorService with form classification, performance scoring, and feedback generation")
    
    async def save_keypoints(self, session_id: str, data: Dict[str, Any]) -> Dict[str, int]:
        """Save keypoint data for a session"""
        try:
            return await self.keypoint_storage.save_keypoints(session_id, data)
        except Exception as e:
            logger.error("Save keypoints failed in orchestrator", exc_info=True)
            raise HTTPException(status_code=500, detail=str(e))
    
    def _run_form_analysis_and_feedback(self, session_id: str, df_kinect: pd.DataFrame) -> Dict[str, Any]:
        """
        Run comprehensive form analysis including classification, scoring, and detailed feedback.
        
        Args:
            session_id: Session identifier for logging
            df_kinect: 3D kinect dataframe (raw joint coordinates)
            
        Returns:
            Complete form assessment dictionary with classification, scoring, and detailed feedback
        """
        try:
            logger.info(f"Starting comprehensive form analysis for session {session_id}")
            
            # Add 3D features to kinect data for classification
            df_kinect_with_features = self.feature_engineering.add_essential_squat_features_3d(df_kinect)
            
            # 1. Run form classification
            form_result = self.squat_form_classification.predict_form_quality(df_kinect_with_features)
            
            logger.info(
                f"Form classification completed for session {session_id}: "
                f"{form_result['classification']} (frames: {form_result['frames_analyzed']})"
            )
            
            # 2. Generate detailed feedback (regardless of classification)
            logger.info(f"Generating detailed feedback for session {session_id}")
            if form_result["classification"] == "bad":
                detailed_feedback = self.squat_feedback.generate_feedback(df_kinect_with_features, classification='bad')
            else:
                detailed_feedback = self.squat_feedback.generate_feedback(df_kinect_with_features)
            logger.info(
                f"Feedback generated for session {session_id}: "
                f"{detailed_feedback['overall_assessment']} "
                f"({detailed_feedback['total_issues']} issues: "
                f"{detailed_feedback['critical_issues']} critical, "
                f"{detailed_feedback['warning_issues']} warnings)"
            )
            
            # Prepare base response
            response = {
                "classification": form_result["classification"],
                "frames_analyzed": form_result["frames_analyzed"],
                "detailed_feedback": detailed_feedback
            }
            
            # 3. Run performance scoring only if classification is "good"
            if form_result["classification"] == "good":
                try:
                    logger.info(f"Starting performance scoring for session {session_id}")
                    
                    # Convert kinect data to sequence for feature extraction 
                    sequence = self.squat_performance_scoring.convert_kinect_to_sequence(
                        df_kinect, 
                        self.feature_engineering.JOINT_ORDER
                    )
                    
                    # Standardize sequence length
                    sequence_std = self.squat_performance_scoring.standardize_sequence_length(sequence)
                    
                    logger.info(f"Sequence standardized: {len(df_kinect)} -> {len(sequence_std)} frames")
                    
                    performance_features = self.feature_engineering.extract_performance_features(sequence_std)
                    
                    scoring_result = self.squat_performance_scoring.predict_performance_score_from_features(
                        performance_features
                    )
                    
                    if scoring_result["success"]:
                        response["performance_score"] = scoring_result["score"]
                        logger.info(
                            f"Performance scoring completed for session {session_id}: "
                            f"score = {scoring_result['score']:.3f} "
                            f"(frames: {scoring_result['frames_processed']})"
                        )
                    else:
                        logger.warning(f"Performance scoring failed for session {session_id}, continuing without score")
                        
                except HTTPException as e:
                    # Log but don't fail the entire request
                    logger.error(f"Performance scoring HTTPException for session {session_id}: {e.detail}")
                except Exception as e:
                    # Log but don't fail the entire request
                    logger.error(f"Unexpected error in performance scoring for session {session_id}: {e}", exc_info=True)
                
                logger.info(f"Performance scoring attempt completed for session {session_id}")
            else:
                logger.info(f"Skipping performance scoring for session {session_id} - classification: {form_result['classification']}")
            
            return response
            
        except HTTPException as e:
            # Re-raise HTTPExceptions from the classification service
            logger.error(f"Form analysis HTTPException for session {session_id}: {e.detail}")
            raise e
        except Exception as e:
            # Handle unexpected errors gracefully
            logger.error(f"Unexpected error in form analysis for session {session_id}: {e}", exc_info=True)
            return {
                "classification": "error",
                "error_message": "Form analysis failed",
                "frames_analyzed": len(df_kinect),
                "detailed_feedback": {
                    'overall_assessment': 'Error',
                    'priority_message': 'Unable to analyze squat form',
                    'total_issues': 0,
                    'critical_issues': 0,
                    'warning_issues': 0,
                    'feedback_by_category': {},
                    'feedback_by_severity': {'critical': [], 'warning': [], 'minor': []},
                    'error': str(e),
                    'frames_analyzed': len(df_kinect)
                }
            }
    
    async def get_skeleton(self, session_id: str) -> Dict[str, Any]:
        """
        Process the CSV for the given session_id and produce the 3D skeleton with comprehensive form analysis.
        Coordinates all services to perform the complete pipeline including form classification, 
        performance scoring, and detailed feedback generation.
        """
        try:
            # Step 1: Load raw keypoint data
            df_raw = self.keypoint_storage.load_keypoints(session_id)
            
            # Preserve FrameNo column
            if 'FrameNo' in df_raw.columns:
                frame_col = df_raw['FrameNo'].copy()
                frames = frame_col.values
            else:
                frames = pd.Series(range(len(df_raw))).values
            
            # Step 2: Rename columns for feature engineering
            df_renamed = self.feature_engineering.rename_columns(df_raw)
            df_renamed['FrameNo'] = frame_col if 'FrameNo' in df_raw.columns else pd.Series(range(len(df_raw)))
            
            # Step 3: Prepare data for exercise detection
            # Remove score columns for feature calculation
            score_cols = [col for col in df_renamed.columns if col.endswith('_score')]
            position_cols = [col for col in df_renamed.columns if col not in score_cols and col != 'FrameNo']
            df_positions = df_renamed[position_cols]
            
            # Step 4: Add essential features for exercise detection
            df_feat = self.feature_engineering.add_essential_squat_features(df_positions)
            
            # Step 5: Detect exercise intervals
            exercise_results = self.exercise_detection.predict_exercise_intervals(df_feat, frames)
            binary_intervals = exercise_results['binary_intervals']
            confidence_intervals = exercise_results['confidence_intervals']
            
            # Step 6: Determine which interval to use
            use_all = False
            intervals = binary_intervals or confidence_intervals
            
            if not intervals and self.process_all_frames:
                use_all = True
            elif not intervals:
                raise HTTPException(
                    status_code=400,
                    detail="No exercise detected in the session. Try adjusting detection parameters."
                )
            
            # Step 7: Filter data based on exercise interval
            if use_all:
                df_filtered = df_renamed.copy()
                start_frame = int(frames[0])
                end_frame = int(frames[-1])
            else:
                # Use the longest interval
                start_frame, end_frame = max(intervals, key=lambda x: x[1] - x[0])
                df_filtered = df_renamed[(df_renamed['FrameNo'] >= start_frame) & 
                                       (df_renamed['FrameNo'] <= end_frame)].copy()
            
            if df_filtered.empty:
                raise HTTPException(
                    status_code=400,
                    detail=f"No frames found between {start_frame} and {end_frame}"
                )
            
            # Step 8: Prepare data for 2D to 3D conversion
            df_for_3d = self.feature_engineering.prepare_for_2d_to_3d(df_filtered)
            
            # Step 9: Convert 2D to 3D
            pred_xy, pred_z = self.pose_2d_to_3d.convert_2d_to_3d(
                df_for_3d, 
                self.feature_engineering.JOINT_ORDER
            )
            
            # Step 10: Create Kinect dataframe and save
            df_kinect = self.pose_2d_to_3d.create_kinect_dataframe(
                pred_xy, pred_z, 
                self.feature_engineering.JOINT_ORDER
            )
            self.keypoint_storage.save_kinect_data(session_id, df_kinect)
            
            # Step 11: Create skeleton data structure
            skeleton = self.pose_2d_to_3d.create_skeleton_data(
                pred_xy, pred_z,
                self.feature_engineering.JOINT_ORDER
            )
            
            # Step 12: Run comprehensive form analysis (classification + scoring + feedback)
            logger.info(f"Running comprehensive form analysis for session {session_id}")
            form_assessment = self._run_form_analysis_and_feedback(session_id, df_kinect)
            
            # Step 13: Prepare final result
            result = {
                'joint_order': self.feature_engineering.JOINT_ORDER,
                'skeleton': skeleton,
                'exercise_interval': {
                    'start_frame': int(start_frame),
                    'end_frame': int(end_frame),
                    'available_intervals': intervals
                },
                'form_assessment': form_assessment
            }
            
            # Log completion with comprehensive info
            feedback_summary = form_assessment['detailed_feedback']
            score_info = f", Score: {form_assessment.get('performance_score', 'N/A')}" if form_assessment.get('performance_score') else ""
            
            logger.info(
                f"Complete pipeline finished for session {session_id}: "
                f"Exercise from frame {start_frame} to {end_frame} "
                f"({len(skeleton)} frames processed), "
                f"Form: {form_assessment['classification']}, "
                f"Assessment: {feedback_summary['overall_assessment']}, "
                f"Issues: {feedback_summary['total_issues']} "
                f"({feedback_summary['critical_issues']} critical){score_info}"
            )
            
            return result
            
        except HTTPException:
            raise
        except FileNotFoundError as e:
            logger.error(f"Session not found: {session_id}")
            raise HTTPException(status_code=404, detail="Session not found")
        except Exception as e:
            logger.error("Error generating 3D skeleton in orchestrator", exc_info=True)
            raise HTTPException(status_code=500, detail=str(e))