from .ModelService import ModelService


class ClassificationService(ModelService):
    def __init__(self, model_uri: str, mlflow_uri: str) -> None:
        super().__init__(
            model_uri=model_uri,
            mlflow_uri=mlflow_uri,
            service_name="ClassificationService",
        )
