import csv
import logging
from pathlib import Path
from typing import Any

import aiofiles
from fastapi import HTTPException

logger = logging.getLogger(__name__)

class PoseDataService:
    KEYPOINT_FIELDS = [
        'nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear',
        'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
        'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
        'left_knee', 'right_knee', 'left_ankle', 'right_ankle'
    ]

    def __init__(self, storage_path: str = "training_data") -> None:
        self.storage_path = Path(storage_path)
        self.storage_path.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.storage_path / "keypoints.csv"
        self._ensure_csv_headers()

    def _ensure_csv_headers(self) -> None:
        if not self.csv_path.exists() or self.csv_path.stat().st_size == 0:
            headers = ["FrameNo"]
            for kp in self.KEYPOINT_FIELDS:
                headers.extend([f"{kp}_x", f"{kp}_y", f"{kp}_score"])

            with open(self.csv_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(headers)

    async def save_keypoints(self, data: dict[str, Any]) -> dict[str, int]:
        try:
            # Build CSV row
            row = [str(data["FrameNo"])]
            for kp in self.KEYPOINT_FIELDS:
                row.extend([
                    f"{data[f'{kp}_x']:.6f}",
                    f"{data[f'{kp}_y']:.6f}",
                    f"{data[f'{kp}_score']:.6f}"
                ])

            # Write to CSV
            async with aiofiles.open(self.csv_path, mode="a") as f:
                await f.write(",".join(row) + "\n")

            logger.info(f"Saved frame {data['FrameNo']}")
            return {"saved_rows": 1}

        except Exception as e:
            logger.error(f"Save failed: {str(e)}", exc_info=True)
            raise HTTPException(500, detail=f"Save error: {str(e)}") from e
