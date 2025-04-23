import csv
import logging
from pathlib import Path
from typing import Any, Dict, List
from datetime import datetime

import aiofiles
import pandas as pd
import joblib
import mlflow
import mlflow.keras
from fastapi import HTTPException

logger = logging.getLogger(__name__)

class PoseService:
    KEYPOINT_FIELDS = [
        'nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear',
        'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
        'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
        'left_knee', 'right_knee', 'left_ankle', 'right_ankle'
    ]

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

    def __init__(
        self,
        storage_path: str = "training_data",
        model_xy_uri: str = "models:/MovenetToKinect/Production",
        model_z_uri: str = "models:/2dTo3d/Production",
        scaler_mn_xy_path: str = "utils/scaler_movenet_xy.pkl",
        scaler_kc_xy_path: str = "utils/scaler_kinect_xy.pkl",
        scaler_kc_xy2z_path: str = "utils/scaler_kinect_xy_for_z.pkl",
        scaler_kc_z_path: str = "utils/scaler_kinect_z.pkl"
    ) -> None:
        self.storage_path = Path(storage_path)
        self.storage_path.mkdir(parents=True, exist_ok=True)

        self.model_xy = mlflow.keras.load_model(model_xy_uri)
        self.model_z  = mlflow.keras.load_model(model_z_uri)

        self.scaler_mn_xy   = joblib.load(scaler_mn_xy_path)
        self.scaler_kc_xy   = joblib.load(scaler_kc_xy_path)
        self.scaler_kc_xy2z = joblib.load(scaler_kc_xy2z_path)
        self.scaler_kc_z    = joblib.load(scaler_kc_z_path)

    def _ensure_csv_headers(self, csv_path: Path) -> None:
        headers = ['FrameNo']
        for kp in self.KEYPOINT_FIELDS:
            headers.extend([f"{kp}_x", f"{kp}_y", f"{kp}_score"])
        with open(csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(headers)

    async def save_keypoints(self, session_id: str, data: Dict[str, Any]) -> Dict[str, int]:
        try:
            files = list(self.storage_path.glob(f"*_{session_id}.csv"))
            if files:
                csv_path = files[0]
            else:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"keypoints_{timestamp}_{session_id}.csv"
                csv_path = self.storage_path / filename
                self._ensure_csv_headers(csv_path)

            row = [str(data['FrameNo'])]
            for kp in self.KEYPOINT_FIELDS:
                row.extend([
                    f"{data[f'{kp}_x']:.6f}",
                    f"{data[f'{kp}_y']:.6f}",
                    f"{data[f'{kp}_score']:.6f}"
                ])

            async with aiofiles.open(csv_path, mode='a') as f:
                await f.write(','.join(row) + '\n')

            logger.info(f"Saved frame {data['FrameNo']} for session {session_id}")
            return {'saved_rows': 1}

        except Exception as e:
            logger.error("Save keypoints failed", exc_info=True)
            raise HTTPException(status_code=500, detail=str(e))

    async def get_skeleton(self, session_id: str) -> Dict[str, Any]:
        """
        Process the CSV for the given session_id and produce the 3D skeleton.
        """
        try:
            files = list(self.storage_path.glob(f"*_{session_id}.csv"))
            if not files:
                raise HTTPException(status_code=404, detail="Session not found")
            csv_path = files[0]

            # Load and clean data
            df = pd.read_csv(csv_path)
            df = df.drop(columns=['FrameNo'])
            df = df.drop(columns=[c for c in df.columns if c.endswith('_score')])

            # Rename and reorder
            df = df.rename(columns=self.RENAME_MAP)
            df = df[self.ORDER]
            df.columns = [c + '_pos2d' for c in df.columns]

            X_input = df.values
            n_frames = X_input.shape[0]

            # 2D→XY
            Xm_scaled      = self.scaler_mn_xy.transform(X_input)
            pred_xy_scaled = self.model_xy.predict(Xm_scaled)
            pred_kinect_xy = self.scaler_kc_xy.inverse_transform(pred_xy_scaled)

            # XY→Z
            Xm2z_scaled   = self.scaler_kc_xy2z.transform(pred_kinect_xy)
            pred_z_scaled = self.model_z.predict(Xm2z_scaled)
            pred_kinect_z = self.scaler_kc_z.inverse_transform(pred_z_scaled)

            # Assemble skeleton frames
            skeleton: List[List[Dict[str, float]]] = []
            for f in range(n_frames):
                frame_joints: List[Dict[str, float]] = []
                for j, name in enumerate(self.JOINT_ORDER):
                    x = float(pred_kinect_xy[f, j*2])
                    y = float(pred_kinect_xy[f, j*2+1])
                    z = float(pred_kinect_z[f, j])
                    frame_joints.append({'name': name, 'x': x, 'y': y, 'z': z})
                skeleton.append(frame_joints)

            return {'joint_order': self.JOINT_ORDER, 'skeleton': skeleton}

        except HTTPException:
            raise
        except Exception as e:
            logger.error("Error generating 3D skeleton", exc_info=True)
            raise HTTPException(status_code=500, detail=str(e))