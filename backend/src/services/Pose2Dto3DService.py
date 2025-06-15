import logging
import numpy as np
import pandas as pd
import joblib
import mlflow
import mlflow.keras
from typing import List, Dict, Tuple

logger = logging.getLogger(__name__)


class Pose2Dto3DService:
    """Service responsible for converting 2D pose keypoints to 3D coordinates"""
    
    def __init__(
        self,
        model_xy_uri: str,
        model_z_uri: str,
        scaler_mn_xy_path: str,
        scaler_kc_xy_path: str,
        scaler_kc_xy2z_path: str,
        scaler_kc_z_path: str,
        mlflow_uri: str = "http://127.0.0.1:4800"
    ):
        # Set MLflow tracking URI
        mlflow.set_tracking_uri(mlflow_uri)
        
        # Load models
        self.model_xy = mlflow.keras.load_model(model_xy_uri)
        self.model_z = mlflow.keras.load_model(model_z_uri)
        
        # Load scalers
        self.scaler_mn_xy = joblib.load(scaler_mn_xy_path)
        self.scaler_kc_xy = joblib.load(scaler_kc_xy_path)
        self.scaler_kc_xy2z = joblib.load(scaler_kc_xy2z_path)
        self.scaler_kc_z = joblib.load(scaler_kc_z_path)
        
        logger.info("Initialized Pose2Dto3DService with 2D to 3D conversion models")
    
    def convert_2d_to_3d(self, df_2d: pd.DataFrame, joint_order: List[str]) -> Tuple[np.ndarray, np.ndarray]:
        """
        Convert 2D pose data to 3D coordinates
        
        Args:
            df_2d: DataFrame with columns ending in '_pos2d'
            joint_order: List of joint names in order
            
        Returns:
            Tuple of (xy_predictions, z_predictions)
        """
        # 2D → XY conversion
        X_input = df_2d.values
        Xm_scaled = self.scaler_mn_xy.transform(X_input)
        pred_xy_scaled = self.model_xy.predict(Xm_scaled, verbose=0)
        pred_kinect_xy = self.scaler_kc_xy.inverse_transform(pred_xy_scaled)
        
        # XY → Z conversion
        Xm2z_scaled = self.scaler_kc_xy2z.transform(pred_kinect_xy)
        pred_z_scaled = self.model_z.predict(Xm2z_scaled, verbose=0)
        pred_kinect_z = self.scaler_kc_z.inverse_transform(pred_z_scaled)
        
        logger.info(f"Converted {len(df_2d)} frames from 2D to 3D")
        
        return pred_kinect_xy, pred_kinect_z
    
    def create_skeleton_data(self, pred_xy: np.ndarray, pred_z: np.ndarray, 
                           joint_order: List[str]) -> List[List[Dict[str, float]]]:
        """
        Create skeleton data structure from predictions
        
        Args:
            pred_xy: XY predictions
            pred_z: Z predictions
            joint_order: List of joint names
            
        Returns:
            List of frames, each containing list of joints with coordinates
        """
        n_frames = pred_xy.shape[0]
        skeleton = []
        
        for f in range(n_frames):
            frame_joints = []
            for j, name in enumerate(joint_order):
                x = float(pred_xy[f, 2*j])
                y = float(pred_xy[f, 2*j + 1])
                z = float(pred_z[f, j])
                frame_joints.append({'name': name, 'x': x, 'y': y, 'z': z})
            skeleton.append(frame_joints)
        
        return skeleton
    
    def create_kinect_dataframe(self, pred_xy: np.ndarray, pred_z: np.ndarray,
                               joint_order: List[str]) -> pd.DataFrame:
        """
        Create a DataFrame with Kinect 3D coordinates
        
        Args:
            pred_xy: XY predictions
            pred_z: Z predictions
            joint_order: List of joint names
            
        Returns:
            DataFrame with columns for each joint's x, y, z coordinates
        """
        n_frames = pred_xy.shape[0]
        cols = []
        for name in joint_order:
            cols += [f"{name}_x", f"{name}_y", f"{name}_z"]
        
        kinect_arr = np.zeros((n_frames, len(joint_order) * 3), dtype=float)
        for j, name in enumerate(joint_order):
            kinect_arr[:, 3*j + 0] = pred_xy[:, 2*j]
            kinect_arr[:, 3*j + 1] = pred_xy[:, 2*j + 1]
            kinect_arr[:, 3*j + 2] = pred_z[:, j]
        
        df_kinect = pd.DataFrame(kinect_arr, columns=cols)
        return df_kinect