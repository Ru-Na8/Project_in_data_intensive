import logging
from fastapi import HTTPException, APIRouter, UploadFile, File
from services.ClassificationService import ClassificationService
import pandas as pd
from io import BytesIO
from typing import Dict, Any


logger = logging.getLogger(__name__)


class ClassificationController:
    def __init__(self, classification_service: ClassificationService) -> None:
        self.classification_service = classification_service
        self.router = APIRouter(prefix="/api/v1/weakest-link")
        self.router.add_api_route(
            "/predict", self.predict_weakest_link, methods=["POST"]
        )

    async def predict_weakest_link(
        self, file: UploadFile = File(...)
    ) -> Dict[str, Any]:
        try:
            logger.info(f"Received prediction request: {file}")
            contents = await file.read()
            input_df = pd.read_csv(BytesIO(contents))
            predictions = self.classification_service.get_prediction(input_df)
            logger.info(f"Prediction successful: {predictions}")
            return {"predictions": predictions}
        except ValueError as e:
            logger.error(f"Prediction failed: {str(e)}", exc_info=True)
            raise HTTPException(
                status_code=422, detail=f"Prediction failed: Feature Names Mismatch"
            )
        except Exception as e:
            logger.error(f"Prediction failed: {str(e)}", exc_info=True)
            raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")
       
