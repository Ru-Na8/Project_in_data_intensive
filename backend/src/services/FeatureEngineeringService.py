import logging
import numpy as np
import pandas as pd
from typing import Dict

logger = logging.getLogger(__name__)


class FeatureEngineeringService:
    """Service responsible for feature engineering operations"""
    
    # Constants
    EPSILON = 1e-10  # Small value to prevent division by zero
    
    RENAME_MAP = {
        'nose_x': 'head_x', 'nose_y': 'head_y',
        'left_wrist_x': 'left_hand_x', 'left_wrist_y': 'left_hand_y',
        'right_wrist_x': 'right_hand_x', 'right_wrist_y': 'right_hand_y',
        'left_ankle_x': 'left_foot_x', 'left_ankle_y': 'left_foot_y',
        'right_ankle_x': 'right_foot_x', 'right_ankle_y': 'right_foot_y'
    }
    
    ORDER = [
        'head_x', 'head_y',
        'left_shoulder_x', 'left_shoulder_y', 'right_shoulder_x', 'right_shoulder_y',
        'left_elbow_x', 'left_elbow_y', 'right_elbow_x', 'right_elbow_y',
        'left_hand_x', 'left_hand_y', 'right_hand_x', 'right_hand_y',
        'left_hip_x', 'left_hip_y', 'right_hip_x', 'right_hip_y',
        'left_knee_x', 'left_knee_y', 'right_knee_x', 'right_knee_y',
        'left_foot_x', 'left_foot_y', 'right_foot_x', 'right_foot_y'
    ]
    
    JOINT_ORDER = [
        'head',
        'left_shoulder', 'left_elbow',
        'right_shoulder', 'right_elbow',
        'left_hand', 'right_hand',
        'left_hip', 'right_hip',
        'left_knee', 'right_knee',
        'left_foot', 'right_foot'
    ]


    
    def __init__(self):
        pass
    
    def rename_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply column renaming based on RENAME_MAP"""
        return df.rename(columns=self.RENAME_MAP)
    
    def prepare_for_2d_to_3d(self, df: pd.DataFrame) -> pd.DataFrame:
        """Prepare dataframe for 2D to 3D conversion"""
        # Drop FrameNo and score columns
        df_filtered = df.drop(columns=['FrameNo'], errors='ignore')
        df_filtered = df_filtered.drop(columns=[c for c in df_filtered.columns if c.endswith('_score')])
        
        # Rename columns
        df_filtered = self.rename_columns(df_filtered)
        
        # Reorder columns
        df_filtered = df_filtered[self.ORDER]
        
        # Add suffix
        df_filtered.columns = [c + '_pos2d' for c in df_filtered.columns]
        
        return df_filtered
    
    def _calculate_distance(self, df: pd.DataFrame, joint1: str, joint2: str) -> np.ndarray:
        """Calculate Euclidean distance between two joints in 2D space"""
        return np.sqrt(((df[[f"{joint1}_x", f"{joint1}_y"]].values -
                        df[[f"{joint2}_x", f"{joint2}_y"]].values) ** 2).sum(axis=1))
    
    def _calculate_angle(self, df: pd.DataFrame, j1: str, j2: str, j3: str) -> np.ndarray:
        """Calculate angle between three joints where j2 is the vertex in 2D space"""
        v1 = df[[f"{j1}_x", f"{j1}_y"]].values - df[[f"{j2}_x", f"{j2}_y"]].values
        v2 = df[[f"{j3}_x", f"{j3}_y"]].values - df[[f"{j2}_x", f"{j2}_y"]].values
        dot = (v1 * v2).sum(axis=1)
        mag1 = np.linalg.norm(v1, axis=1)
        mag2 = np.linalg.norm(v2, axis=1)
        
        # Handle potential division by zero
        mag_product = mag1 * mag2
        mag_product = np.where(mag_product == 0, 1e-10, mag_product)
        cos = np.clip(dot / mag_product, -1.0, 1.0)
        return np.degrees(np.arccos(cos))
    
    def _calculate_angle_with_vertical(self, df: pd.DataFrame, joint1: str, joint2: str) -> np.ndarray:
        """Calculate angle between joint1-joint2 vector and vertical axis"""
        # Vector from joint2 to joint1
        v = df[[f"{joint1}_x", f"{joint1}_y"]].values - df[[f"{joint2}_x", f"{joint2}_y"]].values
        
        # Vertical vector (0, -1) - negative because y-axis typically points down
        vertical = np.array([0, -1]).reshape(1, 2)
        
        # Dot product
        dot_product = (v * vertical).sum(axis=1)
        
        # Magnitudes
        mag1 = np.linalg.norm(v, axis=1)
        mag2 = 1  # Magnitude of vertical unit vector
        
        # Cosine of the angle
        cos_angle = np.clip(dot_product / (mag1 * mag2), -1.0, 1.0)
        
        # Angle in degrees
        return np.degrees(np.arccos(cos_angle))
    
    def add_essential_squat_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add the essential features for squat classification"""
        df_new = df.copy()
        
        # Make sure dataframe is sorted by frame number for temporal features
        if 'video_id' in df_new.columns and 'FrameNo' in df_new.columns:
            df_new = df_new.sort_values(by=['video_id', 'FrameNo'])
        elif 'FrameNo' in df_new.columns:
            df_new = df_new.sort_values(by='FrameNo')
        
        # Create a synthetic neck position from shoulders
        if 'neck_x' not in df.columns:
            df_new['neck_x'] = (df['left_shoulder_x'] + df['right_shoulder_x']) / 2
            df_new['neck_y'] = (df['left_shoulder_y'] + df['right_shoulder_y']) / 2
        
        # 1. Calculate person height (using neck to mid-hip distance)
        df_new['mid_hip_x'] = (df['left_hip_x'] + df['right_hip_x']) / 2
        df_new['mid_hip_y'] = (df['left_hip_y'] + df['right_hip_y']) / 2
        df_new['person_height'] = self._calculate_distance(df_new, 'neck', 'mid_hip')
        
        # 2. Simplified squat depth metric (normalized)
        df_new['avg_squat_depth'] = ((df['left_hip_y'] - df['left_knee_y']) +
                                    (df['right_hip_y'] - df['right_knee_y'])) / 2
        df_new['normalized_squat_depth'] = df_new['avg_squat_depth'] / df_new['person_height']
        
        # 3. Knee-to-toe relationship (horizontal distance)
        df_new['left_knee_over_toes'] = (df['left_knee_x'] - df['left_foot_x']) / df_new['person_height']
        df_new['right_knee_over_toes'] = (df['right_knee_x'] - df['right_foot_x']) / df_new['person_height']
        df_new['avg_knee_over_toes'] = (df_new['left_knee_over_toes'] + df_new['right_knee_over_toes']) / 2
        
        # 4. Torso angle relative to vertical
        df_new['torso_angle'] = self._calculate_angle_with_vertical(df_new, 'neck', 'mid_hip')
        
        # 5. Temporal feature: frame-to-frame change in squat depth
        if 'video_id' in df_new.columns:
            df_new['depth_velocity'] = df_new.groupby('video_id')['normalized_squat_depth'].diff()
        else:
            # For single-video inference
            df_new['depth_velocity'] = df_new['normalized_squat_depth'].diff()
        
        # Replace NaN values in the first frame of each video with 0
        df_new['depth_velocity'] = df_new['depth_velocity'].fillna(0)
        
        return df_new
    
    # =============================================================================
    # 3D FEATURE ENGINEERING METHODS (for form classification)
    # =============================================================================
    
    def _calculate_distance_3d(self, df: pd.DataFrame, joint1_prefix: str, joint2_prefix: str) -> np.ndarray:
        """Calculate Euclidean distance between two joints in 3D space"""
        dist = np.sqrt(
            (df[f'{joint1_prefix}_x'] - df[f'{joint2_prefix}_x'])**2 +
            (df[f'{joint1_prefix}_y'] - df[f'{joint2_prefix}_y'])**2 +
            (df[f'{joint1_prefix}_z'] - df[f'{joint2_prefix}_z'])**2
        )
        return dist
    
    def _calculate_angle_3d(self, df: pd.DataFrame, joint1_prefix: str, joint2_prefix: str, joint3_prefix: str) -> np.ndarray:
        """Calculate angle between three joints where joint2 is the vertex in 3D space"""
        # Vector from joint2 to joint1
        v1x = df[f'{joint1_prefix}_x'] - df[f'{joint2_prefix}_x']
        v1y = df[f'{joint1_prefix}_y'] - df[f'{joint2_prefix}_y']
        v1z = df[f'{joint1_prefix}_z'] - df[f'{joint2_prefix}_z']

        # Vector from joint2 to joint3
        v2x = df[f'{joint3_prefix}_x'] - df[f'{joint2_prefix}_x']
        v2y = df[f'{joint3_prefix}_y'] - df[f'{joint2_prefix}_y']
        v2z = df[f'{joint3_prefix}_z'] - df[f'{joint2_prefix}_z']

        # Dot product
        dot_product = v1x * v2x + v1y * v2y + v1z * v2z

        # Magnitudes
        mag1 = np.sqrt(v1x**2 + v1y**2 + v1z**2)
        mag2 = np.sqrt(v2x**2 + v2y**2 + v2z**2)

        # Handle potential division by zero
        mag_product = mag1 * mag2
        mag_product = np.where(mag_product == 0, self.EPSILON, mag_product)

        # Cosine of the angle
        cos_angle = dot_product / mag_product

        # Clamp to prevent numerical errors
        cos_angle = np.clip(cos_angle, -1.0, 1.0)

        # Angle in degrees
        angle = np.arccos(cos_angle) * 180 / np.pi

        return angle
    
    def _calculate_angle_with_vertical_3d(self, df: pd.DataFrame, joint1_prefix: str, joint2_prefix: str) -> np.ndarray:
        """Calculate angle between joint1-joint2 vector and vertical axis in 3D space"""
        # Vector from joint2 to joint1
        vx = df[f'{joint1_prefix}_x'] - df[f'{joint2_prefix}_x']
        vy = df[f'{joint1_prefix}_y'] - df[f'{joint2_prefix}_y']
        vz = df[f'{joint1_prefix}_z'] - df[f'{joint2_prefix}_z']

        # Vertical vector (0, 1, 0) for y-up coordinate system
        vertical_x = 0
        vertical_y = 1
        vertical_z = 0

        # Dot product
        dot_product = vx * vertical_x + vy * vertical_y + vz * vertical_z

        # Magnitudes
        mag1 = np.sqrt(vx**2 + vy**2 + vz**2)
        mag2 = 1  # Magnitude of vertical unit vector

        # Handle potential division by zero
        mag1 = np.where(mag1 == 0, self.EPSILON, mag1)

        # Cosine of the angle
        cos_angle = dot_product / (mag1 * mag2)

        # Clamp to prevent numerical errors
        cos_angle = np.clip(cos_angle, -1.0, 1.0)

        # Angle in degrees
        angle = np.arccos(cos_angle) * 180 / np.pi

        return angle
    
    def add_essential_squat_features_3d(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add engineered features for 3D squat quality analysis"""
        df_new = df.copy()

        # Create a synthetic neck position from shoulders
        df_new['neck_x'] = (df['left_shoulder_x'] + df['right_shoulder_x']) / 2
        df_new['neck_y'] = (df['left_shoulder_y'] + df['right_shoulder_y']) / 2
        df_new['neck_z'] = (df['left_shoulder_z'] + df['right_shoulder_z']) / 2

        # 1. Calculate person height (using neck to mid-hip distance)
        df_new['mid_hip_x'] = (df['left_hip_x'] + df['right_hip_x']) / 2
        df_new['mid_hip_y'] = (df['left_hip_y'] + df['right_hip_y']) / 2
        df_new['mid_hip_z'] = (df['left_hip_z'] + df['right_hip_z']) / 2

        df_new['person_height'] = self._calculate_distance_3d(df_new, 'neck', 'mid_hip')

        # 2. Simplified squat depth metric (normalized)
        df_new['avg_squat_depth'] = ((df['left_hip_y'] - df['left_knee_y']) +
                                     (df['right_hip_y'] - df['right_knee_y'])) / 2
        df_new['normalized_squat_depth'] = df_new['avg_squat_depth'] / df_new['person_height']

        # 3. Knee-to-toe relationship (horizontal distance)
        df_new['left_knee_over_toes'] = (df['left_knee_x'] - df['left_foot_x']) / df_new['person_height']
        df_new['right_knee_over_toes'] = (df['right_knee_x'] - df['right_foot_x']) / df_new['person_height']
        df_new['avg_knee_over_toes'] = (df_new['left_knee_over_toes'] + df_new['right_knee_over_toes']) / 2

        # 4. Torso angle relative to vertical
        df_new['torso_angle'] = self._calculate_angle_with_vertical_3d(df_new, 'neck', 'mid_hip')

        # 5. Knee angles
        df_new['left_knee_angle'] = self._calculate_angle_3d(df_new, 'left_hip', 'left_knee', 'left_foot')
        df_new['right_knee_angle'] = self._calculate_angle_3d(df_new, 'right_hip', 'right_knee', 'right_foot')
        df_new['avg_knee_angle'] = (df_new['left_knee_angle'] + df_new['right_knee_angle']) / 2

        # 6. Hip angles
        df_new['left_hip_angle'] = self._calculate_angle_3d(df_new, 'left_shoulder', 'left_hip', 'left_knee')
        df_new['right_hip_angle'] = self._calculate_angle_3d(df_new, 'right_shoulder', 'right_hip', 'right_knee')
        df_new['avg_hip_angle'] = (df_new['left_hip_angle'] + df_new['right_hip_angle']) / 2

        # 7. Temporal feature: frame-to-frame change in squat depth
        df_new['depth_velocity'] = df_new['normalized_squat_depth'].diff()
        df_new['depth_velocity'] = df_new['depth_velocity'].fillna(0)

        return df_new
    
    # =============================================================================
    # 3D FEATURE ENGINEERING METHODS (for form classification)
    # =============================================================================
        
    def __init__(self):

        self.joint_map = {name: idx for idx, name in enumerate(self.JOINT_ORDER)}
    
    def get_joint(self, frame, joint_name):
        """Get joint position by name from 3D sequence frame"""
        return frame[self.joint_map[joint_name]]

    def get_joint_coord(self, frame, joint_name, coord):
        """Get specific coordinate (x=0, y=1, z=2) of a joint by name"""
        coord_map = {'x': 0, 'y': 1, 'z': 2}
        if isinstance(coord, str):
            coord = coord_map[coord]
        return frame[self.joint_map[joint_name], coord]

    def calculate_angle(self, p1, p2, p3):
        """Calculate angle between three points"""
        v1 = p1 - p2
        v2 = p3 - p2
        cosine_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8)
        angle = np.arccos(np.clip(cosine_angle, -1.0, 1.0))
        return np.degrees(angle)

    def extract_performance_features(self, sequence):
        """
        Extract engineered features for squat quality assessment using joint names
        This method extracts 57 biomechanical features per frame for performance scoring.
        
        Args:
            sequence: 3D numpy array of shape (frames, joints, coordinates)
            
        Returns:
            Feature array of shape (frames, 57)
        """
        features = []

        # Calculate baselines from first 5 frames using joint names
        baseline_frames = sequence[:5]
        left_heel_baseline = np.mean([self.get_joint_coord(frame, 'left_foot', 'y') for frame in baseline_frames])
        right_heel_baseline = np.mean([self.get_joint_coord(frame, 'right_foot', 'y') for frame in baseline_frames])

        # Baseline knee width (distance between knees)
        baseline_knee_width = np.mean([
            np.linalg.norm(self.get_joint(frame, 'right_knee') - self.get_joint(frame, 'left_knee'))
            for frame in baseline_frames
        ])

        for frame in sequence:
            frame_features = []

            # Raw joint positions (39 features: 13 joints × 3 coordinates)
            frame_features.extend(frame.flatten())

            # Knee angles using joint names for clarity
            left_knee_angle = self.calculate_angle(
                self.get_joint(frame, 'left_hip'),
                self.get_joint(frame, 'left_knee'),
                self.get_joint(frame, 'left_foot')
            )
            right_knee_angle = self.calculate_angle(
                self.get_joint(frame, 'right_hip'),
                self.get_joint(frame, 'right_knee'),
                self.get_joint(frame, 'right_foot')
            )
            frame_features.extend([left_knee_angle, right_knee_angle])

            # Back angle (spine alignment)
            spine_vector = self.get_joint(frame, 'left_shoulder') - self.get_joint(frame, 'head')
            back_angle = np.degrees(np.arccos(np.dot(spine_vector, [0, 1, 0]) /
                                            (np.linalg.norm(spine_vector) + 1e-8)))
            frame_features.append(back_angle)

            # Knee symmetry (distance between knees)
            knee_symmetry = np.linalg.norm(
                self.get_joint(frame, 'left_knee') - self.get_joint(frame, 'right_knee')
            )
            frame_features.append(knee_symmetry)

            # Center of mass
            com = np.mean(frame, axis=0)
            frame_features.extend(com)

            # Knee alignment with feet
            left_knee_alignment = (self.get_joint_coord(frame, 'left_knee', 'x') -
                                 self.get_joint_coord(frame, 'left_foot', 'x'))
            right_knee_alignment = (self.get_joint_coord(frame, 'right_knee', 'x') -
                                  self.get_joint_coord(frame, 'right_foot', 'x'))
            frame_features.extend([left_knee_alignment, right_knee_alignment])

            # Knee width ratio
            current_knee_width = np.linalg.norm(
                self.get_joint(frame, 'right_knee') - self.get_joint(frame, 'left_knee')
            )
            knee_width_ratio = current_knee_width / (baseline_knee_width + 1e-8)
            frame_features.append(knee_width_ratio)

            # Knee narrowing (valgus collapse indicator)
            knee_narrowing = max(0, (baseline_knee_width - current_knee_width) / baseline_knee_width)
            frame_features.append(knee_narrowing)

            # Bilateral knee caving
            knee_midpoint_x = (self.get_joint_coord(frame, 'left_knee', 'x') +
                             self.get_joint_coord(frame, 'right_knee', 'x')) / 2
            foot_midpoint_x = (self.get_joint_coord(frame, 'left_foot', 'x') +
                             self.get_joint_coord(frame, 'right_foot', 'x')) / 2
            bilateral_caving = abs(knee_midpoint_x - foot_midpoint_x)
            frame_features.append(bilateral_caving)

            # Heel lift detection
            current_left_heel = self.get_joint_coord(frame, 'left_foot', 'y')
            current_right_heel = self.get_joint_coord(frame, 'right_foot', 'y')
            left_heel_lift = max(0, left_heel_baseline - current_left_heel)
            right_heel_lift = max(0, right_heel_baseline - current_right_heel)
            frame_features.extend([left_heel_lift, right_heel_lift])

            # Ankle angles (dorsiflexion/plantarflexion)
            left_ankle_angle = self.calculate_angle(
                self.get_joint(frame, 'left_knee'),
                self.get_joint(frame, 'left_foot'),
                self.get_joint(frame, 'left_foot') + np.array([0.1, 0, 0])
            )
            right_ankle_angle = self.calculate_angle(
                self.get_joint(frame, 'right_knee'),
                self.get_joint(frame, 'right_foot'),
                self.get_joint(frame, 'right_foot') + np.array([0.1, 0, 0])
            )
            frame_features.extend([left_ankle_angle, right_ankle_angle])

            # Balance/stability (distance from COM to foot base)
            foot_midpoint = (self.get_joint(frame, 'left_foot') + self.get_joint(frame, 'right_foot')) / 2
            com_foot_distance = np.linalg.norm(com[:2] - foot_midpoint[:2])  # 2D distance (x,z plane)
            frame_features.append(com_foot_distance)

            # Additional biomechanical features using joint names

            # Hip angle (trunk lean)
            left_hip_angle = self.calculate_angle(
                self.get_joint(frame, 'left_shoulder'),
                self.get_joint(frame, 'left_hip'),
                self.get_joint(frame, 'left_knee')
            )
            right_hip_angle = self.calculate_angle(
                self.get_joint(frame, 'right_shoulder'),
                self.get_joint(frame, 'right_hip'),
                self.get_joint(frame, 'right_knee')
            )
            frame_features.extend([left_hip_angle, right_hip_angle])

            # Shoulder symmetry
            shoulder_symmetry = np.linalg.norm(
                self.get_joint(frame, 'left_shoulder') - self.get_joint(frame, 'right_shoulder')
            )
            frame_features.append(shoulder_symmetry)

            # Elbow position relative to shoulder (arm position)
            left_elbow_shoulder_distance = np.linalg.norm(
                self.get_joint(frame, 'left_elbow') - self.get_joint(frame, 'left_shoulder')
            )
            right_elbow_shoulder_distance = np.linalg.norm(
                self.get_joint(frame, 'right_elbow') - self.get_joint(frame, 'right_shoulder')
            )
            frame_features.extend([left_elbow_shoulder_distance, right_elbow_shoulder_distance])

            # Depth measurement (how deep is the squat)
            hip_midpoint_y = (self.get_joint_coord(frame, 'left_hip', 'y') +
                            self.get_joint_coord(frame, 'right_hip', 'y')) / 2
            knee_midpoint_y = (self.get_joint_coord(frame, 'left_knee', 'y') +
                             self.get_joint_coord(frame, 'right_knee', 'y')) / 2
            squat_depth = hip_midpoint_y - knee_midpoint_y  # Negative when hips below knees
            frame_features.append(squat_depth)

            features.append(frame_features)

        return np.array(features)