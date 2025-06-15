import logging
import numpy as np
import pandas as pd
from typing import Dict, List, Any
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class FeedbackItem:
    """Individual feedback item with severity and message"""
    category: str
    severity: str  # 'critical', 'warning', 'minor'
    message: str
    metric_value: float
    threshold: float


class SquatFeedbackService:
    """Service for generating focused squat form feedback on key issues"""
    
    def __init__(self):
        # Simplified thresholds for the 5 key feedback areas
        self.thresholds = {
            # Forward lean (degrees from vertical)
            'forward_lean_critical': 45,    # > 45 degrees = critical forward lean
            'forward_lean_warning': 30,     # > 30 degrees = warning
            
            # Heel lift (normalized by person height)
            'heel_lift_critical': 0.05,     # > 5% of height = critical
            'heel_lift_warning': 0.02,      # > 2% of height = warning
            
            # Squat depth (knee angles in degrees)
            'depth_target': 90,             # Target: <= 90 degrees (parallel or below)
            'depth_warning': 100,           # > 100 degrees = not deep enough
            'depth_critical': 120,          # > 120 degrees = too shallow
            
            # Knee caving/stability
            'knee_caving_critical': 0.08,   # > 8% of baseline width = critical
            'knee_caving_warning': 0.05,    # > 5% of baseline width = warning
            
            # Balance/instability
            'instability_critical': 0.15,   # Normalized distance from feet
            'instability_warning': 0.10,
        }
    
    def _analyze_forward_lean(self, df: pd.DataFrame) -> List[FeedbackItem]:
        """Analyze forward lean during squat"""
        feedback = []
        
        if 'torso_angle' not in df.columns:
            return feedback
        
        # Find the deepest part of the squat for analysis
        if 'avg_knee_angle' in df.columns:
            deepest_idx = df['avg_knee_angle'].idxmin()
        elif 'normalized_squat_depth' in df.columns:
            deepest_idx = df['normalized_squat_depth'].idxmax()
        else:
            deepest_idx = len(df) // 2  # Fallback to middle frame
        
        torso_angle = df.loc[deepest_idx, 'torso_angle']
        
        if torso_angle > self.thresholds['forward_lean_critical']:
            feedback.append(FeedbackItem(
                category="forward_lean",
                severity="critical",
                message=f"Leaning too far forward ({torso_angle:.1f}°). Keep your chest up and maintain a more upright torso throughout the movement.",
                metric_value=torso_angle,
                threshold=self.thresholds['forward_lean_critical']
            ))
        elif torso_angle > self.thresholds['forward_lean_warning']:
            feedback.append(FeedbackItem(
                category="forward_lean",
                severity="warning",
                message=f"Moderate forward lean detected ({torso_angle:.1f}°). Try to keep your torso more upright by engaging your core.",
                metric_value=torso_angle,
                threshold=self.thresholds['forward_lean_warning']
            ))
        
        return feedback
    
    def _analyze_raised_heels(self, df: pd.DataFrame) -> List[FeedbackItem]:
        """Analyze heel lifting during squat"""
        feedback = []
        
        heel_cols = ['left_heel_lift', 'right_heel_lift']
        available_cols = [col for col in heel_cols if col in df.columns]
        
        if not available_cols:
            return feedback
        
        # Find the maximum heel lift across both sides
        max_lifts = []
        lifting_sides = []
        
        for col in available_cols:
            max_lift = df[col].max()
            if max_lift > self.thresholds['heel_lift_warning']:  # Only consider significant lifts
                max_lifts.append(max_lift)
                side = "left" if "left" in col else "right"
                lifting_sides.append(side)
        
        if max_lifts:
            # Use the worst (maximum) heel lift
            worst_lift = max(max_lifts)
            
            # Create appropriate message based on severity
            if worst_lift > self.thresholds['heel_lift_critical']:
                if len(lifting_sides) > 1:
                    message = "Significant heel lift detected on both sides. Keep your heels planted on the ground throughout the entire movement. Consider improving ankle mobility."
                else:
                    message = f"Significant {lifting_sides[0]} heel lift detected. Keep your heels planted on the ground throughout the entire movement. Consider improving ankle mobility."
                
                feedback.append(FeedbackItem(
                    category="raised_heels",
                    severity="critical",
                    message=message,
                    metric_value=worst_lift,
                    threshold=self.thresholds['heel_lift_critical']
                ))
            elif worst_lift > self.thresholds['heel_lift_warning']:
                if len(lifting_sides) > 1:
                    message = "Minor heel lift detected on both sides. Focus on keeping your weight distributed across your entire foot."
                else:
                    message = f"Minor {lifting_sides[0]} heel lift detected. Focus on keeping your weight distributed across your entire foot."
                
                feedback.append(FeedbackItem(
                    category="raised_heels",
                    severity="warning",
                    message=message,
                    metric_value=worst_lift,
                    threshold=self.thresholds['heel_lift_warning']
                ))
        
        return feedback
    
    def _analyze_squat_depth(self, df: pd.DataFrame) -> List[FeedbackItem]:
        """Analyze squat depth based on knee angles"""
        feedback = []
        
        # Use average knee angle if available, otherwise check individual angles
        if 'avg_knee_angle' in df.columns:
            min_avg_angle = df['avg_knee_angle'].min()
            
            if min_avg_angle > self.thresholds['depth_critical']:
                feedback.append(FeedbackItem(
                    category="squat_depth",
                    severity="critical",
                    message=f"Not going deep enough (min angle: {min_avg_angle:.1f}°). Aim to get your thighs parallel to the ground (90° or less).",
                    metric_value=min_avg_angle,
                    threshold=self.thresholds['depth_target']
                ))
            elif min_avg_angle > self.thresholds['depth_warning']:
                feedback.append(FeedbackItem(
                    category="squat_depth",
                    severity="warning",
                    message=f"Could go deeper (min angle: {min_avg_angle:.1f}°). Try to reach at least parallel (90°) for better muscle activation.",
                    metric_value=min_avg_angle,
                    threshold=self.thresholds['depth_target']
                ))
        
        # Only check individual knee angles if no average is available
        else:
            knee_cols = ['left_knee_angle', 'right_knee_angle']
            available_knee_cols = [col for col in knee_cols if col in df.columns]
            
            if available_knee_cols:
                # Get both angles and find the average of the minimum values
                min_angles = []
                for col in available_knee_cols:
                    min_angles.append(df[col].min())
                
                # Use the average of the minimum angles to avoid side-specific messages
                avg_min_angle = sum(min_angles) / len(min_angles)
                
                # Generate one consolidated message
                if avg_min_angle > self.thresholds['depth_critical']:
                    feedback.append(FeedbackItem(
                        category="squat_depth",
                        severity="critical",
                        message=f"Not going deep enough (min angle: {avg_min_angle:.1f}°). Aim to get your thighs parallel to the ground (90° or less).",
                        metric_value=avg_min_angle,
                        threshold=self.thresholds['depth_target']
                    ))
                elif avg_min_angle > self.thresholds['depth_warning']:
                    feedback.append(FeedbackItem(
                        category="squat_depth",
                        severity="warning",
                        message=f"Could go deeper (min angle: {avg_min_angle:.1f}°). Try to reach at least parallel (90°) for better muscle activation.",
                        metric_value=avg_min_angle,
                        threshold=self.thresholds['depth_target']
                    ))
        
        return feedback
    
    def _analyze_knee_caving(self, df: pd.DataFrame) -> List[FeedbackItem]:
        """Analyze knee caving/stability"""
        feedback = []
        
        # Prioritize bilateral_caving over knee_narrowing to avoid duplicates
        if 'bilateral_caving' in df.columns:
            max_caving = df['bilateral_caving'].max()
            
            if max_caving > self.thresholds['knee_caving_critical']:
                feedback.append(FeedbackItem(
                    category="knee_caving",
                    severity="critical",
                    message="Significant knee caving detected. Focus on pushing your knees out and strengthening your glutes and hip abductors.",
                    metric_value=max_caving,
                    threshold=self.thresholds['knee_caving_critical']
                ))
            elif max_caving > self.thresholds['knee_caving_warning']:
                feedback.append(FeedbackItem(
                    category="knee_caving",
                    severity="warning",
                    message="Minor knee caving detected. Try to keep your knees tracking over your toes throughout the movement.",
                    metric_value=max_caving,
                    threshold=self.thresholds['knee_caving_warning']
                ))
        
        # Only check knee_narrowing if bilateral_caving is not available
        elif 'knee_narrowing' in df.columns:
            max_narrowing = df['knee_narrowing'].max()
            
            if max_narrowing > self.thresholds['knee_caving_critical']:
                feedback.append(FeedbackItem(
                    category="knee_caving",
                    severity="critical",
                    message=f"Knees collapsing inward significantly ({max_narrowing:.1%}). Focus on maintaining knee width throughout the movement.",
                    metric_value=max_narrowing,
                    threshold=self.thresholds['knee_caving_critical']
                ))
            elif max_narrowing > self.thresholds['knee_caving_warning']:
                feedback.append(FeedbackItem(
                    category="knee_caving",
                    severity="warning",
                    message=f"Some knee narrowing detected ({max_narrowing:.1%}). Try to maintain your starting knee width.",
                    metric_value=max_narrowing,
                    threshold=self.thresholds['knee_caving_warning']
                ))
        
        return feedback
    
    def _analyze_instability(self, df: pd.DataFrame) -> List[FeedbackItem]:
        """Analyze balance and stability issues"""
        feedback = []
        
        if 'com_foot_distance' in df.columns:
            max_instability = df['com_foot_distance'].max()
            
            if max_instability > self.thresholds['instability_critical']:
                feedback.append(FeedbackItem(
                    category="instability",
                    severity="critical",
                    message="Very unstable movement detected. Focus on keeping your weight centered over your feet throughout the movement.",
                    metric_value=max_instability,
                    threshold=self.thresholds['instability_critical']
                ))
            elif max_instability > self.thresholds['instability_warning']:
                feedback.append(FeedbackItem(
                    category="instability",
                    severity="warning",
                    message="Some balance instability detected. Try to maintain your center of mass over your base of support.",
                    metric_value=max_instability,
                    threshold=self.thresholds['instability_warning']
                ))
        
        return feedback
    
    def generate_feedback(self, df_kinect_with_features: pd.DataFrame, classification: str = None) -> Dict[str, Any]:
        """
        Generate focused feedback on the 5 key squat form issues
        
        Args:
            df_kinect_with_features: DataFrame with 3D kinect data and engineered features
            classification: Overall squat classification ('good' or 'bad')
            
        Returns:
            Dictionary containing categorized feedback and summary
        """
        try:
            logger.info("Generating focused squat feedback (5 key areas)")
            
            all_feedback = []
            
            # Run the 5 core analysis functions
            all_feedback.extend(self._analyze_squat_depth(df_kinect_with_features))
            all_feedback.extend(self._analyze_forward_lean(df_kinect_with_features))
            all_feedback.extend(self._analyze_raised_heels(df_kinect_with_features))
            all_feedback.extend(self._analyze_knee_caving(df_kinect_with_features))
            all_feedback.extend(self._analyze_instability(df_kinect_with_features))
            
            # Categorize feedback
            feedback_by_category = {}
            feedback_by_severity = {'critical': [], 'warning': [], 'minor': []}
            
            for item in all_feedback:
                if item.category not in feedback_by_category:
                    feedback_by_category[item.category] = []
                feedback_by_category[item.category].append({
                    'severity': item.severity,
                    'message': item.message,
                    'metric_value': item.metric_value,
                    'threshold': item.threshold
                })
                feedback_by_severity[item.severity].append({
                    'category': item.category,
                    'message': item.message,
                    'metric_value': item.metric_value,
                    'threshold': item.threshold
                })
            
            # Generate summary - more diplomatic messaging
            total_issues = len(all_feedback)
            critical_count = len(feedback_by_severity['critical'])
            warning_count = len(feedback_by_severity['warning'])
            
            # Check for logical consistency with classification
            if classification == 'bad':
                # If classified as bad, override assessment to reflect poor form
                overall_assessment = "Form Issues Detected"
                if critical_count > 0:
                    priority_message = f"Address {critical_count} critical issue(s) first."
                elif warning_count > 0:
                    priority_message = f"Work on {warning_count} improvement(s)."
                else:
                    priority_message = "Multiple form issues detected."
            else:
                # More diplomatic assessment for good classification
                if critical_count > 0:
                    overall_assessment = "Areas for Improvement"
                    priority_message = f"Address {critical_count} critical issue(s) first."
                elif warning_count > 0:
                    overall_assessment = "Minor Improvements Available"
                    priority_message = f"Work on {warning_count} minor improvement(s)."
                else:
                    # Neutral message when no specific issues found
                    overall_assessment = "No Major Issues Detected"
                    priority_message = "No specific feedback available on key form metrics."
            
            logger.info(f"Focused feedback generated: {total_issues} total issues ({critical_count} critical, {warning_count} warnings)")
            
            return {
                'overall_assessment': overall_assessment,
                'priority_message': priority_message,
                'total_issues': total_issues,
                'critical_issues': critical_count,
                'warning_issues': warning_count,
                'feedback_by_category': feedback_by_category,
                'feedback_by_severity': feedback_by_severity,
                'frames_analyzed': len(df_kinect_with_features)
            }
            
        except Exception as e:
            logger.error(f"Error generating focused feedback: {e}", exc_info=True)
            return {
                'overall_assessment': 'Error',
                'priority_message': 'Unable to analyze squat form',
                'total_issues': 0,
                'critical_issues': 0,
                'warning_issues': 0,
                'feedback_by_category': {},
                'feedback_by_severity': {'critical': [], 'warning': [], 'minor': []},
                'error': str(e),
                'frames_analyzed': len(df_kinect_with_features) if df_kinect_with_features is not None else 0
            }