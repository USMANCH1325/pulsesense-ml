from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["cpu_usage", "memory_usage", "latency_ms", "req_per_sec"]


def train_model(data_path: str = "data/telemetry.csv", model_path: str = "models/anomaly_pipeline.joblib") -> None:
    df = pd.read_csv(data_path)
    X = df[FEATURES]
    y_true = df["is_anomaly"]

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("detector", IsolationForest(n_estimators=150, contamination=0.03, random_state=42)),
    ])

    pipeline.fit(X)
    raw_preds = pipeline.predict(X)
    y_pred = (raw_preds == -1).astype(int)

    print("Training Evaluation:")
    print(classification_report(y_true, y_pred, target_names=["Normal", "Anomaly"]))

    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "pipeline": pipeline,
        "features": FEATURES,
        "baseline_samples": X.sample(min(1000, len(X)), random_state=42).to_dict(orient="list"),
    }
    joblib.dump(artifact, model_path)
    print(f"Model artifact saved to {model_path}")


if __name__ == "__main__":
    train_model()
