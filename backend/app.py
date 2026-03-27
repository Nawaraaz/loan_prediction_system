import sys
import os

# allow backend to see model folder
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from flask import Flask, request, jsonify
from model.explain_engine import explain_prediction

app = Flask(__name__)


# ---------------------------
# Home Route (Health Check)
# ---------------------------
@app.route("/")
def home():
    return "Explainable Loan Risk API is running"


# ---------------------------
# Prediction Route
# ---------------------------
@app.route("/predict", methods=["POST"])
def predict():

    # safely read json
    data = request.get_json(silent=True)

    if not data:
        return jsonify({"error": "Invalid or missing JSON"}), 400

    dataset = data.get("dataset")
    features = data.get("features")

    if not dataset or not features:
        return jsonify({"error": "Missing dataset or features"}), 400

    try:
        result = explain_prediction(features, dataset)
        return jsonify(result)

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ---------------------------
# Run Server
# ---------------------------
if __name__ == "__main__":
    app.run(debug=True)