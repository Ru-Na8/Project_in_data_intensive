from fastapi import HTTPException, APIRouter
from service.classification_service import ClassificationService
from fastapi import HTTPException, APIRouter, UploadFile, File
import pandas as pd
from io import BytesIO

class ClassificationController:
    def __init__(self, classification_service: ClassificationService):
        self.classification_service = classification_service
        self.router = APIRouter(prefix="/weakest-link")
        self.router.add_api_route("/predict", self.predict_weakest_link, methods=["POST"])

    async def predict_weakest_link(self, file: UploadFile = File(...)):
        try:
            contents = await file.read()
            input_df = pd.read_csv(BytesIO(contents))
            print('reading')
            predictions = self.classification_service.get_predict(input_df)
            print('predict')
            return {"predictions": predictions}
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")