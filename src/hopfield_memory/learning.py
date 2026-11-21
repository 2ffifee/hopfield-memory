import numpy as np


def hebbian_weights(patterns: np.ndarray) -> np.ndarray:
    patterns = np.asarray(patterns, dtype=float)

    if (
        patterns.ndim != 2
        or patterns.shape[0] == 0
        or patterns.shape[1] == 0
    ):
        raise ValueError("Patterns must be a non-empty 2D array")

    if not np.isin(patterns, [-1, 1]).all():
        raise ValueError("Patterns must contain only -1 and 1")

    n_neurons = patterns.shape[1]

    weights = patterns.T @ patterns / n_neurons
    np.fill_diagonal(weights, 0)

    return weights