from pathlib import Path
import joblib
import numpy as np
from flask import Flask, jsonify, request, send_from_directory

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "student_performance_model.joblib"
METRICS_PATH = BASE_DIR / "model" / "metrics.json"

app = Flask(__name__, static_folder="frontend", static_url_path="")
FEATURES = [
    "study_hours", "attendance", "previous_score",
    "assignments_completed", "sleep_hours", "participation"
]

def load_model():
    if not MODEL_PATH.exists():
        raise RuntimeError("Model not found. Run: python train_model.py")
    return joblib.load(MODEL_PATH)

model = load_model()

@app.get("/")
def home():
    return send_from_directory(app.static_folder, "index.html")

@app.get("/api/health")
def health():
    return jsonify({"status": "ok", "message": "Student Predictor API is running"})

@app.get("/api/stats")
def stats():
    metrics = {}
    if METRICS_PATH.exists():
        import json
        metrics = json.loads(METRICS_PATH.read_text())
    return jsonify({
        "model": "Random Forest Regressor",
        "target": "Predicted exam score (0-100)",
        "features": FEATURES,
        "metrics": metrics
    })

@app.post("/api/predict")
def predict():
    data = request.get_json(silent=True) or {}
    try:
        values = {
            "study_hours": float(data["study_hours"]),
            "attendance": float(data["attendance"]),
            "previous_score": float(data["previous_score"]),
            "assignments_completed": float(data["assignments_completed"]),
            "sleep_hours": float(data["sleep_hours"]),
            "participation": float(data["participation"])
        }
    except (KeyError, TypeError, ValueError):
        return jsonify({"error": "Please provide all six fields as numbers."}), 400

    limits = {
        "study_hours": (0, 16),
        "attendance": (0, 100),
        "previous_score": (0, 100),
        "assignments_completed": (0, 100),
        "sleep_hours": (0, 16),
        "participation": (0, 10)
    }
    for key, value in values.items():
        low, high = limits[key]
        if not low <= value <= high:
            return jsonify({"error": f"{key.replace('_', ' ').title()} must be between {low} and {high}."}), 400

    row = [[values[name] for name in FEATURES]]
    score = float(np.clip(model.predict(row)[0], 0, 100))
    if score >= 85:
        category, advice = "Excellent", "Excellent work. Keep your routine consistent and continue reviewing."
    elif score >= 70:
        category, advice = "Good", "You are doing well. Focus on weak topics and keep assignments on schedule."
    elif score >= 50:
        category, advice = "Needs Improvement", "Increase focused study time, improve attendance, and review previous mistakes."
    else:
        category, advice = "At Risk", "Create a weekly study plan, attend classes regularly, and ask for support early."

    return jsonify({
        "predicted_score": round(score, 1),
        "category": category,
        "advice": advice,
        "disclaimer": "This is an educational estimate from a demonstration model, not a guaranteed exam result."
    })

if __name__ == "__main__":
    app.run(debug=True)
