from unittest.mock import MagicMock

import mlflow
import pytest

from services.ModelService import ModelService


class TestModelService:
    def test_should_raise_value_error_when_model_uri_is_empty(self):
        with pytest.raises(ValueError, match="The 'model_uri' parameter cannot be empty."):
            ModelService("", "http://mlflow", "TestService")

    def test_should_raise_value_error_when_mlflow_uri_is_empty(self):
        with pytest.raises(ValueError, match="The 'mlflow_uri' parameter cannot be empty."):
            ModelService("dummy_model_uri", "", "TestService")

    def test_should_set_tracking_uri_when_initialized(self, monkeypatch):
        tracking_uris = []

        def fake_set_tracking_uri(uri):
            tracking_uris.append(uri)

        monkeypatch.setattr(mlflow, "set_tracking_uri", fake_set_tracking_uri)
        ModelService("dummy_model_uri", "http://mlflow", "TestService")
        assert tracking_uris == ["http://mlflow"]

    def test_should_return_correct_prediction_when_model_loaded_successfully(self, monkeypatch):
        mock_model = MagicMock()
        fake_prediction = MagicMock()
        fake_prediction.tolist.return_value = [1, 2, 3]
        mock_model.predict.return_value = fake_prediction

        monkeypatch.setattr(mlflow.pyfunc, "load_model", lambda uri: mock_model)
        service = ModelService("dummy_model_uri", "http://mlflow", "TestService")
        result = service.get_prediction("dummy_input")
        assert result == [1, 2, 3]

    def test_should_call_predict_with_input_when_get_prediction_called(self, monkeypatch):
        mock_model = MagicMock()
        fake_prediction = MagicMock()
        fake_prediction.tolist.return_value = [1, 2, 3]
        mock_model.predict.return_value = fake_prediction

        monkeypatch.setattr(mlflow.pyfunc, "load_model", lambda uri: mock_model)
        service = ModelService("dummy_model_uri", "http://mlflow", "TestService")
        service.get_prediction("dummy_input")
        mock_model.predict.assert_called_once_with("dummy_input")

    def test_should_load_model_only_once_when_get_prediction_called_multiple_times(
        self, monkeypatch
    ):
        call_count = 0

        def fake_load_model(uri):
            nonlocal call_count
            call_count += 1
            mock_model = MagicMock()
            fake_prediction = MagicMock()
            fake_prediction.tolist.return_value = [1, 2, 3]
            mock_model.predict.return_value = fake_prediction
            return mock_model

        monkeypatch.setattr(mlflow.pyfunc, "load_model", fake_load_model)
        service = ModelService("dummy_model_uri", "http://mlflow", "TestService")
        service.get_prediction("input1")
        service.get_prediction("input2")
        assert call_count == 1

    def test_should_raise_value_error_when_value_error_raised_during_prediction(self, monkeypatch):
        mock_model = MagicMock()
        mock_model.predict.side_effect = ValueError("Feature mismatch")
        monkeypatch.setattr(mlflow.pyfunc, "load_model", lambda uri: mock_model)
        service = ModelService("dummy_model_uri", "http://mlflow", "TestService")

        with pytest.raises(ValueError, match="Feature mismatch"):
            service.get_prediction("dummy_input")

    def test_should_log_error_when_value_error_raised_during_prediction(self, monkeypatch, caplog):
        mock_model = MagicMock()
        mock_model.predict.side_effect = ValueError("Feature mismatch")
        monkeypatch.setattr(mlflow.pyfunc, "load_model", lambda uri: mock_model)
        service = ModelService("dummy_model_uri", "http://mlflow", "TestService")

        with pytest.raises(ValueError):
            service.get_prediction("dummy_input")

        log_messages = [record.message for record in caplog.records]
        assert any(
            "Prediction Error. Feature Names Mismatch: Feature mismatch" in message
            for message in log_messages
        )

    def test_should_raise_exception_when_exception_raised_during_prediction(self, monkeypatch):
        mock_model = MagicMock()
        mock_model.predict.side_effect = Exception("Generic error")
        monkeypatch.setattr(mlflow.pyfunc, "load_model", lambda uri: mock_model)
        service = ModelService("dummy_model_uri", "http://mlflow", "TestService")

        with pytest.raises(Exception, match="Generic error"):
            service.get_prediction("dummy_input")

    def test_should_log_error_when_exception_raised_during_prediction(self, monkeypatch, caplog):
        mock_model = MagicMock()
        mock_model.predict.side_effect = Exception("Generic error")
        monkeypatch.setattr(mlflow.pyfunc, "load_model", lambda uri: mock_model)
        service = ModelService("dummy_model_uri", "http://mlflow", "TestService")

        with pytest.raises(Exception):
            service.get_prediction("dummy_input")

        log_messages = [record.message for record in caplog.records]
        assert any(
            "Prediction Error: Generic error" in message for message in log_messages
        )
