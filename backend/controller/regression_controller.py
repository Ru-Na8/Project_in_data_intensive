from fastapi import HTTPException, APIRouter
from pydantic import BaseModel
from typing import Dict, List
from service.linear_regression_service import LinearRegressionService
from fastapi import HTTPException, APIRouter, UploadFile, File
import pandas as pd
from io import BytesIO

class RegressionController:
    def __init__(self, linear_regression_service: LinearRegressionService):
        self.linear_regression_service = linear_regression_service
        self.router = APIRouter()
        self.router.add_api_route("/predict", self.predict_expert_score, methods=["POST"])

    async def predict_expert_score(self, file: UploadFile = File(...)):
        try:
            contents = await file.read()
            input_df = pd.read_csv(BytesIO(contents))
            print('reading')
            predictions = self.linear_regression_service.get_predict(input_df)
            print('predict')
            return {"expert_scores": predictions}
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")