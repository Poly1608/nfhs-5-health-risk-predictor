"""
STEP 7 — Flask Web Application
Loads trained NFHS-5 model and serves a prediction API + HTML frontend.
"""

import os
import joblib
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, render_template, send_from_directory

app = Flask(__name__)

MODEL_PATH = "models/nfhs_rf_model.pkl"
ENC_PATH   = "models/label_encoder.pkl"
META_PATH  = "models/feature_meta.pkl"

# ── Load model at startup ─────────────────────────────────────────────────────
pipeline = None
label_enc = None
feature_meta = None

def load_model():
    global pipeline, label_enc, feature_meta
    if not os.path.exists(MODEL_PATH):
        print("  Model not found — running training pipeline first…")
        os.system("python train.py")
    pipeline     = joblib.load(MODEL_PATH)
    label_enc    = joblib.load(ENC_PATH)
    feature_meta = joblib.load(META_PATH)
    print("  ✓ Model loaded")


# ── Routes ────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(force=True)

        # Build input dataframe in exact feature order
        features = feature_meta["all"]
        row = {f: data.get(f, 0) for f in features}
        df_input = pd.DataFrame([row])

        proba   = pipeline.predict_proba(df_input)[0]
        pred_idx = np.argmax(proba)
        pred_label = label_enc.classes_[pred_idx]

        confidence = float(proba[pred_idx])
        class_probs = {
            cls: float(p)
            for cls, p in zip(label_enc.classes_, proba)
        }

        advice = {
            "Low":    "✅ Good health indicators. Maintain regular ANC visits and child vaccinations.",
            "Medium": "⚠️ Moderate risk. Ensure institutional delivery, full vaccination, and iron supplements.",
            "High":   "🚨 High risk. Immediate interventions needed: facility delivery, ANC, nutrition support.",
        }

        return jsonify({
            "prediction":   pred_label,
            "confidence":   round(confidence * 100, 1),
            "probabilities": {k: round(v*100, 1) for k, v in class_probs.items()},
            "advice":       advice[pred_label],
            "status":       "success",
        })

    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 400


@app.route("/api/model-info")
def model_info():
    return jsonify({
        "model_type":   str(type(pipeline.named_steps["clf"]).__name__),
        "features":     feature_meta["all"],
        "classes":      list(label_enc.classes_),
        "dataset":      "NFHS-5 India District Health Survey (data.gov.in)",
        "target":       "Child Health Risk Category (Low / Medium / High)",
    })


@app.route("/static/<path:filename>")
def static_files(filename):
    return send_from_directory("static", filename)


if __name__ == "__main__":
    load_model()
    print("\n  🚀 NFHS Health Predictor running on http://127.0.0.1:5000\n")
    app.run(debug=True, host="0.0.0.0", port=5000)
