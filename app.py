"""
OptiCrop - Smart Agricultural Production Optimization Engine
==============================================================
Flask Backend Application

Provides:
- Home page with input form (N, P, K, temperature, humidity, ph, rainfall)
- /predict route that validates input, scales it, and returns crop recommendation
- /about route describing the project
- Basic input validation + error handling
"""

import pickle
import numpy as np
from flask import Flask, render_template, request

app = Flask(__name__)

# ---------------------------------------------------------------------------
# Load trained model artifacts (produced by train_model.py)
# ---------------------------------------------------------------------------
MODEL_PATH = "models/crop_model.pkl"
SCALER_PATH = "models/scaler.pkl"
ENCODER_PATH = "models/label_encoder.pkl"

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)
with open(SCALER_PATH, "rb") as f:
    scaler = pickle.load(f)
with open(ENCODER_PATH, "rb") as f:
    label_encoder = pickle.load(f)

FEATURE_ORDER = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]

# Valid ranges used for basic input validation (based on dataset min/max)
VALID_RANGES = {
    "N": (0, 140),
    "P": (0, 145),
    "K": (0, 205),
    "temperature": (0, 50),
    "humidity": (0, 100),
    "ph": (0, 14),
    "rainfall": (0, 300),
}

# Short agronomic notes shown alongside the prediction (static reference info)
CROP_NOTES = {
    "rice": "Thrives in high humidity and heavy rainfall with warm temperatures.",
    "maize": "Prefers moderate rainfall, warm temperatures, and well-drained soil.",
    "chickpea": "Grows well in cooler temperatures with low to moderate rainfall.",
    "kidneybeans": "Needs moderate temperature and rainfall with good drainage.",
    "pigeonpeas": "Tolerant of drought; suited to semi-arid regions.",
    "mothbeans": "Highly drought-tolerant, ideal for arid and semi-arid soils.",
    "mungbean": "Requires warm climate with moderate rainfall.",
    "blackgram": "Grows best in warm conditions with moderate soil moisture.",
    "lentil": "Prefers cool growing season with low rainfall.",
    "pomegranate": "Suited to semi-arid climates with hot, dry summers.",
    "banana": "Needs high humidity, warm temperature, and consistent rainfall.",
    "mango": "Prefers a tropical climate with a distinct dry season.",
    "grapes": "Grows best in moderate temperature with controlled irrigation.",
    "watermelon": "Requires warm temperature and moderate water availability.",
    "muskmelon": "Prefers warm, dry climate with well-drained sandy soil.",
    "apple": "Needs a cooler climate with well-defined seasons.",
    "orange": "Prefers subtropical climate with moderate rainfall.",
    "papaya": "Grows well in warm, humid climates with good drainage.",
    "coconut": "Requires high humidity and consistent rainfall in coastal regions.",
    "cotton": "Needs warm temperature and moderate rainfall during growth.",
    "jute": "Requires high humidity and heavy rainfall.",
    "coffee": "Prefers cool, humid climate with shaded, well-drained soil.",
}


def validate_inputs(values: dict):
    """Return a list of validation error messages (empty list if all valid)."""
    errors = []
    for key, (low, high) in VALID_RANGES.items():
        val = values.get(key)
        if val is None:
            errors.append(f"{key} is required.")
            continue
        if val < low or val > high:
            errors.append(f"{key} should be between {low} and {high} (got {val}).")
    return errors


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        raw_values = {
            "N": request.form.get("N"),
            "P": request.form.get("P"),
            "K": request.form.get("K"),
            "temperature": request.form.get("temperature"),
            "humidity": request.form.get("humidity"),
            "ph": request.form.get("ph"),
            "rainfall": request.form.get("rainfall"),
        }

        # Type conversion with error handling
        try:
            values = {k: float(v) for k, v in raw_values.items()}
        except (TypeError, ValueError):
            return render_template(
                "index.html",
                error="All fields must contain valid numeric values.",
                form_values=raw_values,
            )

        # Range validation
        errors = validate_inputs(values)
        if errors:
            return render_template(
                "index.html",
                error=" ".join(errors),
                form_values=raw_values,
            )

        # Build feature vector in correct order, scale, predict
        feature_vector = np.array([[values[col] for col in FEATURE_ORDER]])
        scaled_vector = scaler.transform(feature_vector)

        prediction_encoded = model.predict(scaled_vector)[0]
        crop_name = label_encoder.inverse_transform([prediction_encoded])[0]

        # Confidence score (probability of predicted class), if supported
        confidence = None
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(scaled_vector)[0]
            confidence = round(float(np.max(proba)) * 100, 2)

        note = CROP_NOTES.get(crop_name, "")

        return render_template(
            "result.html",
            crop=crop_name.capitalize(),
            confidence=confidence,
            note=note,
            inputs=values,
        )

    except Exception as exc:  # pragma: no cover - defensive catch-all
        return render_template("index.html", error=f"Something went wrong: {exc}")


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
