import csv
from pathlib import Path
import logging
import aiofiles
from fastapi import HTTPException

logger = logging.getLogger(__name__)

class PoseDataService:
    def __init__(self, storage_path: str = "training_data"):
        self.storage_path = Path(storage_path)
        self.storage_path.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.storage_path / "keypoints.csv"
        self._ensure_csv_headers()

    def _ensure_csv_headers(self):
        if not self.csv_path.exists() or self.csv_path.stat().st_size == 0:
            with open(self.csv_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "timestamp",
                    "keypoint_id", 
                    "x",
                    "y",
                    "score",
                    "name"
            ])
    async def save_keypoints(self, data: dict):
        try:
            csv_content = []
            for idx, kp in enumerate(data["keypoints"]):
                csv_content.append(
                    f"{data['timestamp']},"
                    f"{idx},"
                    f"{kp['x']:.6f},"
                    f"{kp['y']:.6f},"
                    f"{kp['score']:.6f},"
                    f"{kp['name']}\n" 
                )

            async with aiofiles.open(self.csv_path, mode="a") as f:
                await f.writelines(csv_content)

            logger.info(f"Saved {len(csv_content)} keypoints")
            return {"saved_rows": len(csv_content)}

        except Exception as e:
            logger.error(f"Save failed: {str(e)}", exc_info=True)
            raise HTTPException(500, detail=f"Save error: {str(e)}")