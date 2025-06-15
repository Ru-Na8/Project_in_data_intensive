import logging
from typing import Any, Dict

from fastapi import APIRouter, HTTPException
from services.PoseOrchestratorService import PoseOrchestratorService
from schemas.pose import PoseDataCreate

logger = logging.getLogger(__name__)


class PoseController:
    def __init__(self, pose_orchestrator_service: PoseOrchestratorService) -> None:
        self.pose_orchestrator_service = pose_orchestrator_service
        self.router = APIRouter(prefix="/api/v1/pose")

        self.router.add_api_route(
            "/save-keypoints/{session_id}",
            self.save_pose_keypoints,
            methods=["POST"]
        )

        self.router.add_api_route(
            "/generate-skeleton/{session_id}",
            self.generate_skeleton,
            methods=["GET"]
        )

    async def save_pose_keypoints(
        self,
        session_id: str,
        pose_data: PoseDataCreate
    ) -> Dict[str, Any]:
        try:
            logger.info(f"Received frame {pose_data.FrameNo} for session {session_id}")
            result = await self.pose_orchestrator_service.save_keypoints(
                session_id, 
                pose_data.model_dump()
            )
            return {"status": "success", **result}
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"Error in save_pose_keypoints: {e}", exc_info=True)
            raise HTTPException(status_code=500, detail="Internal server error")

    async def generate_skeleton(
        self,
        session_id: str
    ) -> Dict[str, Any]:
        try:
            skeleton_data = await self.pose_orchestrator_service.get_skeleton(session_id)
            return {"status": "success", **skeleton_data}
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"Error in generate_skeleton: {e}", exc_info=True)
            raise HTTPException(status_code=500, detail="Internal server error")