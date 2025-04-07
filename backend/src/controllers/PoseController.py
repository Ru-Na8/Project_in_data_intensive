import logging
from typing import Any

from fastapi import APIRouter, HTTPException

from schemas.pose import PoseDataCreate
from services.PoseDataService import PoseDataService

logger = logging.getLogger(__name__)

class PoseController:
    def __init__(self) -> None:
        self.pose_service = PoseDataService()
        self.router = APIRouter(prefix="/api/v1/pose")
        self.router.add_api_route(
            "/save-keypoints",
            self.save_pose_keypoints,
            methods=["POST"]
        )

    async def save_pose_keypoints(self, pose_data: PoseDataCreate) -> dict[str, Any]:
        try:
            logger.info(f"Received pose data at {pose_data.timestamp}")
            result = await self.pose_service.save_keypoints(pose_data.model_dump()
)
            return {"status": "success", **result}
        except HTTPException as he:
            raise he
        except Exception as e:
            logger.error(f"Unexpected error: {str(e)}", exc_info=True)
            raise HTTPException(
                status_code=500,
                detail="Internal server error"
            ) from e

