import numpy as np
from src.drift import calculate_psi
from src.generate_data import generate_telemetry


def test_generate_telemetry_shape():
    df = generate_telemetry(n_samples=200, seed=1)
    assert len(df) == 200
    assert list(df.columns) == ["cpu_usage", "memory_usage", "latency_ms", "req_per_sec", "is_anomaly"]


def test_psi_detects_shift():
    rng = np.random.default_rng(0)
    baseline = rng.normal(50, 5, 1000)
    shifted = rng.normal(75, 5, 1000)
    assert calculate_psi(baseline, baseline) < 0.05
    assert calculate_psi(baseline, shifted) > 0.25
