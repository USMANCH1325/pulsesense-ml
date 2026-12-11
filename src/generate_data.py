from pathlib import Path
import numpy as np
import pandas as pd


def generate_telemetry(n_samples: int = 5000, seed: int = 42, inject_anomalies: bool = True) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 20 * np.pi, n_samples)

    cpu = np.clip(45 + 15 * np.sin(t) + rng.normal(0, 4, n_samples), 5, 100)
    memory = np.clip(60 + 8 * np.cos(t * 0.5) + rng.normal(0, 3, n_samples), 10, 100)
    req_per_sec = np.clip(250 + 80 * np.sin(t) + rng.normal(0, 15, n_samples), 20, 600)
    latency_ms = np.clip(25 + 0.08 * req_per_sec + 0.2 * cpu + rng.normal(0, 5, n_samples), 5, 1000)

    labels = np.zeros(n_samples, dtype=int)

    if inject_anomalies:
        n_anomalies = int(n_samples * 0.03)
        anomaly_idx = rng.choice(n_samples, size=n_anomalies, replace=False)
        cpu[anomaly_idx] = rng.uniform(90, 99.9, size=n_anomalies)
        latency_ms[anomaly_idx] = rng.uniform(350, 950, size=n_anomalies)
        labels[anomaly_idx] = 1

    return pd.DataFrame({
        "cpu_usage": np.round(cpu, 2),
        "memory_usage": np.round(memory, 2),
        "latency_ms": np.round(latency_ms, 2),
        "req_per_sec": np.round(req_per_sec, 2),
        "is_anomaly": labels,
    })


if __name__ == "__main__":
    out_dir = Path("data")
    out_dir.mkdir(exist_ok=True)
    df = generate_telemetry()
    df.to_csv(out_dir / "telemetry.csv", index=False)
    print(f"Saved {len(df)} rows to data/telemetry.csv (anomalies: {df['is_anomaly'].sum()})")
