# PulseSense: Streaming Anomaly & Concept Drift Detector

A lightweight, production-ready machine learning pipeline for detecting anomalies and statistical concept drift in multivariate system telemetry (CPU, memory, latency, and throughput).

## Features
- **Synthetic Telemetry Generator**: Simulates realistic diurnal server metrics with injected point anomalies and gradual distribution shifts.
- **Unsupervised Anomaly Detection**: Trains an `IsolationForest` pipeline with `StandardScaler` preprocessing.
- **Population Stability Index (PSI) Drift Monitor**: Detects feature distribution shifts between training baselines and live inference windows.
- **REST Inference API**: Low-latency prediction and drift-check endpoints built with FastAPI.

## Quickstart

```bash
# 1. Clone and set up environment
git clone https://github.com/yourusername/pulsesense-ml.git
cd pulsesense-ml
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Generate synthetic dataset & train model
python -m src.generate_data
python -m src.train

# 3. Start the inference server
uvicorn src.api:app --reload
```

## Example API Request

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"cpu_usage": 94.2, "memory_usage": 88.5, "latency_ms": 410.0, "req_per_sec": 120.0}'
```
