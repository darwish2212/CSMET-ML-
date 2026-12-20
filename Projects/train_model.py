from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "model"
DATA_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

# Reproducible synthetic data for the first working version.
# Replace this CSV with a real, appropriately licensed student dataset for research use.
rng = np.random.default_rng(42)
n = 1800
study_hours = rng.uniform(0, 10, n)
attendance = rng.uniform(35, 100, n)
previous_score = rng.uniform(25, 100, n)
assignments = rng.uniform(20, 100, n)
sleep_hours = rng.uniform(3.5, 10, n)
participation = rng.uniform(0, 10, n)

noise = rng.normal(0, 7, n)
score = (
    7 + 2.3 * study_hours + 0.20 * attendance
    + 0.25 * previous_score + 0.12 * assignments
    + 0.75 * sleep_hours + 0.65 * participation + noise
)
score = np.clip(score, 0, 100)

df = pd.DataFrame({
    "study_hours": study_hours,
    "attendance": attendance,
    "previous_score": previous_score,
    "assignments_completed": assignments,
    "sleep_hours": sleep_hours,
    "participation": participation,
    "exam_score": score
})
df.to_csv(DATA_DIR / "student_performance.csv", index=False)

features = [
    "study_hours", "attendance", "previous_score",
    "assignments_completed", "sleep_hours", "participation"
]
X = df[features]
y = df["exam_score"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestRegressor(
    n_estimators=180, max_depth=12, min_samples_leaf=2, random_state=42, n_jobs=-1
)
model.fit(X_train, y_train)
predictions = model.predict(X_test)

metrics = {
    "mae": round(float(mean_absolute_error(y_test, predictions)), 2),
    "rmse": round(float(np.sqrt(mean_squared_error(y_test, predictions))), 2),
    "r2": round(float(r2_score(y_test, predictions)), 3),
    "training_rows": int(len(X_train)),
    "testing_rows": int(len(X_test)),
    "dataset_type": "Synthetic demonstration dataset"
}
joblib.dump(model, MODEL_DIR / "student_performance_model.joblib")
(MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
print("Training completed.")
print(json.dumps(metrics, indent=2))
