from fastapi import HTTPException, APIRouter
from pydantic import BaseModel
from typing import Dict, List
from service.model_service import ModelService

class PredictionRequest(BaseModel):
    model_name: str
    features: Dict[str, List[float]]

class RegressionController:
    def __init__(self, model_service: ModelService):
        self.model_service = model_service
        self.router = APIRouter() 
        
        self.router.add_api_route("/predict", self.predict, methods=["POST"])

    async def predict(self, request: PredictionRequest):
        """Handle POST requests for making predictions."""
        try:
            expert_score = self.model_service.predict(request.model_name, request.features)
            return {"expert_score": expert_score}
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

    

