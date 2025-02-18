import pytest
import pandas as pd
from io import BytesIO
from fastapi import HTTPException
from unittest.mock import MagicMock

from controllers.ClassificationController import ClassificationController
from services.ClassificationService import ClassificationService


class FakeUploadFile:
    def __init__(self, content: bytes):
        self.content = content

    async def read(self):
        return self.content


class TestClassificationController:
    def test_should_add_predict_route_when_initialized(self):
        fake_service = MagicMock(spec=ClassificationService)
        controller = ClassificationController(fake_service)
        route_paths = [route.path for route in controller.router.routes]
        assert "/api/v1/weakest-link/predict" in route_paths

    @pytest.mark.asyncio
    async def test_should_return_predictions_when_file_is_valid(self):
        fake_prediction = [1, 0, 1]
        fake_service = MagicMock(spec=ClassificationService)
        fake_service.get_prediction.return_value = fake_prediction

        controller = ClassificationController(fake_service)
        csv_content = b"col1,col2\n1,2\n3,4\n"
        fake_file = FakeUploadFile(csv_content)

        result = await controller.predict_weakest_link(fake_file)
        assert result == {"predictions": fake_prediction}

    @pytest.mark.asyncio
    async def test_should_raise_http_exception_500_when_classification_service_throws_exception(self):
        fake_service = MagicMock(spec=ClassificationService)
        fake_service.get_prediction.side_effect = Exception("Test exception")

        controller = ClassificationController(fake_service)
        csv_content = b"col1,col2\n1,2\n3,4\n"
        fake_file = FakeUploadFile(csv_content)

        with pytest.raises(HTTPException) as excinfo:
            await controller.predict_weakest_link(fake_file)
        assert excinfo.value.status_code == 500

    @pytest.mark.asyncio
    async def test_should_raise_http_exception_422_when_classification_service_throws_value_error(self):
        fake_service = MagicMock(spec=ClassificationService)
        fake_service.get_prediction.side_effect = ValueError("Test value error")

        controller = ClassificationController(fake_service)
        csv_content = b"col1,col2\n1,2\n3,4\n"
        fake_file = FakeUploadFile(csv_content)

        with pytest.raises(HTTPException) as excinfo:
            await controller.predict_weakest_link(fake_file)
        assert excinfo.value.status_code == 422
