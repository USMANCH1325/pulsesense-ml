import numpy as np


def calculate_psi(expected: np.ndarray, actual: np.ndarray, buckets: int = 10) -> float:
    """Calculate Population Stability Index (PSI) between baseline and live feature distributions."""
    breakpoints = np.percentile(expected, np.linspace(0, 100, buckets + 1))
    breakpoints[0] = -np.inf
    breakpoints[-1] = np.inf

    expected_counts = np.histogram(expected, bins=breakpoints)[0] / len(expected)
    actual_counts = np.histogram(actual, bins=breakpoints)[0] / len(actual)

    eps = 1e-6
    expected_counts = np.clip(expected_counts, eps, None)
    actual_counts = np.clip(actual_counts, eps, None)

    psi_value = np.sum((actual_counts - expected_counts) * np.log(actual_counts / expected_counts))
    return float(round(psi_value, 4))
