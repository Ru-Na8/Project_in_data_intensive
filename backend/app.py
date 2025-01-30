from flask import Flask, request, jsonify
from flask_cors import CORS
from model_service import ModelService

class FlaskApp:
    def __init__(self, model_service: ModelService):
        """Initialize the Flask app with the injected model service."""
        self.app = Flask(__name__)
        CORS(self.app)
        
        self.model_service = model_service
        self._setup_routes()

    def _setup_routes(self):
        """Setup the API routes."""
        self.app.add_url_rule('/predict', 'predict_expert_score', self.predict_expert_score, methods=['POST'])

    def predict_expert_score(self):
        """Handle the /predict route."""
        data = request.get_json()

        if not data:
            return jsonify({"status": "error", "message": "No data provided"}), 400

        model_name = data.get("model_name")
        features = data.get("features")

        if not model_name or not features:
            return jsonify({"status": "error", "message": "Model name or features missing"}), 400

        # Call the model service to get the expert score prediction
        try:
            expert_score = self.model_service.predict(model_name, features)
        except Exception as e:
            return jsonify({"status": "error", "message": f"Prediction failed: {str(e)}"}), 500
        
        return jsonify({"expert_score": expert_score})

    def run(self, **kwargs):
        """Run the Flask app."""
        self.app.run(**kwargs)
