import pytest
import pandas as pd
from io import BytesIO
from fastapi import HTTPException
from unittest.mock import MagicMock

from controllers.RegressionController import RegressionController
from services.LinearRegressionService import LinearRegressionService


class FakeUploadFile:
    def __init__(self, content: bytes):
        self.content = content

    async def read(self):
        return self.content


class TestRegressionController:
    def test_should_add_predict_route_when_initialized(self):
        fake_service = MagicMock(spec=LinearRegressionService)
        controller = RegressionController(fake_service)

        route_paths = [route.path for route in controller.router.routes]
        assert "/api/v1/expert-score/predict" in route_paths

    @pytest.mark.asyncio
    async def test_should_return_predictions_when_file_is_valid(self):
        fake_predictions = [10, 20, 30]
        fake_service = MagicMock(spec=LinearRegressionService)
        fake_service.get_prediction.return_value = fake_predictions
        controller = RegressionController(fake_service)

        csv_content = b"col1,col2\n1,2\n3,4\n"
        fake_file = FakeUploadFile(csv_content)
        result = await controller.predict_expert_score(fake_file)
        assert result == {"predictions": fake_predictions}

    @pytest.mark.asyncio
    async def test_should_raise_http_exception_500_when_value_error_occurs(self):
        fake_service = MagicMock(spec=LinearRegressionService)
        fake_service.get_prediction.side_effect = ValueError("Test value error")
        controller = RegressionController(fake_service)

        csv_content = b"col1,col2\n1,2\n3,4\n"
        fake_file = FakeUploadFile(csv_content)
        with pytest.raises(HTTPException) as exc_info:
            await controller.predict_expert_score(fake_file)
        assert (exc_info.value.status_code, exc_info.value.detail) == (
            500,
            "Feature Names mismatch: Test value error",
        )

    @pytest.mark.asyncio
    async def test_should_raise_http_exception_500_when_exception_occurs(self):
        fake_service = MagicMock(spec=LinearRegressionService)
        fake_service.get_prediction.side_effect = Exception("Test exception")
        controller = RegressionController(fake_service)
        csv_content = b"col1,col2\n1,2\n3,4\n"
        fake_file = FakeUploadFile(csv_content)
        with pytest.raises(HTTPException) as exc_info:
            await controller.predict_expert_score(fake_file)
            
        assert (exc_info.value.status_code, exc_info.value.detail) == (
            500,
            "Prediction failed: Test exception",
        )
