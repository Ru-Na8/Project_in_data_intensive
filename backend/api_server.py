from flask import Flask, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

# Dummy function for testing
def get_expert_score(features):
    return 7.5  

@app.route('/predict', methods=['POST'])
def predict_expert_score():
    data = request.get_json()

    if not data or 'features' not in data:
        return jsonify({"status": "error", "message": "No features provided"}), 400

    features = data['features']
    
    expert_score = get_expert_score(features)
    
    return jsonify({"expert_score": expert_score})

if __name__ == '__main__':
    app.run(debug=True)
