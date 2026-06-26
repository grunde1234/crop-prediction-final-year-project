from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import numpy as np
import os

app = Flask(__name__)
CORS(app)

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.pkl")

try:
    with open(MODEL_PATH, "rb") as f:
        model_data = pickle.load(f)
    model         = model_data["model"]
    label_encoder = model_data["label_encoder"]
    scaler        = model_data["scaler"]
    soil_lookup   = model_data.get("soil_lookup", {})
    print("✅ Model loaded successfully.")
except FileNotFoundError:
    print("⚠️  model.pkl not found. Run train_model.py first.")
    model = None

@app.route("/", methods=["GET"])
def home():
    return jsonify({"message": "Crop Prediction API is running!", "status": "ok"})

@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return jsonify({"error": "Model not loaded. Run train_model.py first."}), 503

    data = request.get_json()
    required = ["N","P","K","temperature","humidity","ph","rainfall"]
    for field in required:
        if field not in data:
            return jsonify({"error": f"Missing field: {field}"}), 400

    try:
        features = np.array([[
            float(data["N"]),float(data["P"]),float(data["K"]),
            float(data["temperature"]),float(data["humidity"]),
            float(data["ph"]),float(data["rainfall"])
        ]])

        features_scaled = scaler.transform(features)
        prediction_encoded = model.predict(features_scaled)[0]
        prediction_proba   = model.predict_proba(features_scaled)[0]
        crop_name = label_encoder.inverse_transform([prediction_encoded])[0]
        soil_type = soil_lookup.get(crop_name, "Loamy Soil")

        top3_indices = np.argsort(prediction_proba)[::-1][:3]
        top3 = [{
            "crop": label_encoder.inverse_transform([i])[0],
            "confidence": round(float(prediction_proba[i])*100, 2),
            "soil_type": soil_lookup.get(label_encoder.inverse_transform([i])[0], "Loamy Soil")
        } for i in top3_indices]

        return jsonify({
            "predicted_crop": crop_name,
            "confidence": round(float(max(prediction_proba))*100, 2),
            "soil_type": soil_type,
            "top3_recommendations": top3
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/crops", methods=["GET"])
def get_crops():
    if model is None:
        return jsonify({"error": "Model not loaded."}), 503
    crops = [{"name": c, "soil_type": soil_lookup.get(c,"—")}
             for c in label_encoder.classes_]
    return jsonify({"crops": crops, "total": len(crops)})

if __name__ == "__main__":
    app.run(debug=True, port=5000)
