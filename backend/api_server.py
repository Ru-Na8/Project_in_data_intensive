from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import json

app = Flask(__name__)
CORS(app)

@app.route('/train', methods=['POST'])
def handle_train():

    if 'file' not in request.files:
        return jsonify({"status": "error", "message": "No file provided"}), 400
    file = request.files['file']

    if file.filename == '':
        return jsonify({"status": "error", "message": "Empty filename"}), 400
    return jsonify({"status": "success"})

@app.route('/predict', methods=['POST'])
def handle_predict():
    if 'file' not in request.files:
        return jsonify({"status": "error", "message": "No file provided"}), 400
    file = request.files['file']
    df = pd.read_csv(file)
    
    # Placeholder for prediction logic
    df['prediction'] = 1  # Replace with actual model inference
    
    return jsonify(df.to_dict(orient='records'))

@app.route('/getMetrics', methods=['GET'])
def get_metrics():
    metrics = {
        "accuracy": 0.95,
        "precision": 0.93,
        "recall": 0.92
    }
    return jsonify(metrics)

if __name__ == '__main__':
    app.run(debug=True)
