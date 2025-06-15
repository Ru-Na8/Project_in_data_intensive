import csv
import logging
from pathlib import Path
from datetime import datetime
from typing import Any, Dict, List

import aiofiles
import pandas as pd

logger = logging.getLogger(__name__)


class KeypointStorageService:
    """Service responsible for storing and retrieving keypoint data"""
    
    KEYPOINT_FIELDS = [
        'nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear',
        'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
        'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
        'left_knee', 'right_knee', 'left_ankle', 'right_ankle'
    ]
    
    def __init__(self, storage_path: str = "training_data"):
        self.storage_path = Path(storage_path)
        self.storage_path.mkdir(parents=True, exist_ok=True)
        self.kinect_path = self.storage_path / "kinect_data"
        self.kinect_path.mkdir(parents=True, exist_ok=True)
        
    def _ensure_csv_headers(self, csv_path: Path) -> None:
        headers = ['FrameNo']
        for kp in self.KEYPOINT_FIELDS:
            headers.extend([f"{kp}_x", f"{kp}_y", f"{kp}_score"])
        with open(csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(headers)
    
    async def save_keypoints(self, session_id: str, data: Dict[str, Any]) -> Dict[str, int]:
        """Save keypoint data to CSV file"""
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
            raise
    
    def load_keypoints(self, session_id: str) -> pd.DataFrame:
        """Load keypoint data from CSV file"""
        files = list(self.storage_path.glob(f"*_{session_id}.csv"))
        if not files:
            raise FileNotFoundError(f"No data found for session {session_id}")
        
        csv_path = files[0]
        return pd.read_csv(csv_path)
    
    def save_kinect_data(self, session_id: str, df: pd.DataFrame) -> Path:
        """Save Kinect 3D coordinates to CSV"""
        kinect_path = self.kinect_path / f"kinect_{session_id}.csv"
        df.to_csv(kinect_path, index=False)
        logger.info(f"Saved Kinect 3D coords to {kinect_path}")
        return kinect_path