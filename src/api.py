from collections import deque
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from src.drift import calculate_psi

MODEL_PATH = Path("models/anomaly_pipeline.joblib")
app = FastAPI(title="PulseSense Anomaly & Drift API", version="1.0.0")

recent_buffer: dict[str, deque] = {}
artifact = None


class TelemetryReading(BaseModel):
    cpu_usage: float = Field(..., ge=0, le=100)
    memory_usage: float = Field(..., ge=0, le=100)
    latency_ms: float = Field(..., ge=0)
    req_per_sec: float = Field(..., ge=0)


@app.on_event("startup")
def load_artifact() -> None:
    global artifact, recent_buffer
    if MODEL_PATH.exists():
        artifact = joblib.load(MODEL_PATH)
        recent_buffer = {feat: deque(maxlen=500) for feat in artifact["features"]}


@app.post("/predict")
def predict(reading: TelemetryReading) -> dict:
    if artifact is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Run `python -m src.train` first.")

    row = reading.model_dump()
    for feat, val in row.items():
        recent_buffer[feat].append(val)

    df = pd.DataFrame([row])[artifact["features"]]
    pred = int(artifact["pipeline"].predict(df)[0])
    score = float(artifact["pipeline"].decision_function(df)[0])

    return {
        "is_anomaly": pred == -1,
        "anomaly_score": round(score, 4),
    }


@app.get("/drift")
def check_drift() -> dict:
    if artifact is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")

    drift_report = {}
    for feat in artifact["features"]:
        live_vals = np.array(recent_buffer[feat])
        if len(live_vals) < 30:
            drift_report[feat] = {"status": "insufficient_samples", "count": len(live_vals)}
            continue
        baseline_vals = np.array(artifact["baseline_samples"][feat])
        psi = calculate_psi(baseline_vals, live_vals)
        status = "stable" if psi < 0.1 else ("moderate_drift" if psi < 0.25 else "severe_drift")
        drift_report[feat] = {"psi": psi, "status": status}

    return {"drift_report": drift_report}
