import numpy as np

def hebbian_weights(patterns: np.ndarray) -> np.ndarray:
    patterns = np.asarray(patterns, dtype=float)

    if patterns.ndim != 2 or 0 in patterns.shape:
        raise ValueError("Patterns must be a non-empty 2D array")

    if not np.isin(patterns, [-1, 1]).all():
        raise ValueError("Patterns must contain only -1 and 1")

    n_neurons = patterns.shape[1]

    weights = patterns.T @ patterns / n_neurons
    np.fill_diagonal(weights, 0)

    return weights

def oja_weights(
    patterns: np.ndarray,
    learning_rate: float = 0.01,
    epochs: int = 100,
    seed: int = 42,
) -> np.ndarray:
    patterns = np.asarray(patterns, dtype=float)

    if patterns.ndim != 2 or 0 in patterns.shape:
        raise ValueError("Patterns must be a non-empty 2D array")

    if not np.isin(patterns, [-1, 1]).all():
        raise ValueError("Patterns must contain only -1 and 1")

    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Learning rate must be positive and finite")

    if not isinstance(epochs, (int, np.integer)) or epochs <= 0:
        raise ValueError("Epochs must be a positive integer")

    n_neurons = patterns.shape[1]
    rng = np.random.default_rng(seed)

    # Oja needs non-zero initial weights
    weights = rng.normal(
        0,
        1 / np.sqrt(n_neurons),
        size=(n_neurons, n_neurons),
    )
    np.fill_diagonal(weights, 0)

    eta = learning_rate / n_neurons

    for _ in range(epochs):
        for pattern in patterns[rng.permutation(len(patterns))]:
            output = weights @ pattern

            weights += eta * (
                np.outer(output, pattern)
                - output[:, None] ** 2 * weights
            )

            np.fill_diagonal(weights, 0)

    return weights