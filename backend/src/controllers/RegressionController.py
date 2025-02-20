import logging
from io import BytesIO
from typing import Any

import pandas as pd
from fastapi import APIRouter, HTTPException, UploadFile

from services.LinearRegressionService import LinearRegressionService

logger = logging.getLogger(__name__)


class RegressionController:
    def __init__(self, linear_regression_service: LinearRegressionService) -> None:
        self.linear_regression_service = linear_regression_service
        self.router = APIRouter(prefix="/api/v1/expert-score")
        self.router.add_api_route("/predict", self.predict_expert_score, methods=["POST"])

    async def predict_expert_score(self, file: UploadFile | None = None) -> dict[str, Any]:
        if file is None:
            raise HTTPException(status_code=400, detail="No file provided")
        try:
            logger.info(f"Received prediction request: {file}")
            contents = await file.read()
            input_df = pd.read_csv(BytesIO(contents))
            predictions = self.linear_regression_service.get_prediction(input_df)
            logger.info(f"Prediction successful: {predictions}")
            return {"predictions": predictions}
        except ValueError as e:
            logger.error(f"Prediction failed: {str(e)}", exc_info=True)
            raise HTTPException(status_code=422, detail=f"Feature Names mismatch: {str(e)}") from e
        except Exception as e:
            logger.error(f"Prediction failed: {str(e)}", exc_info=True)
            raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}") from e
