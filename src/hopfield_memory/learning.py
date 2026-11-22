from typing import Literal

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
    learning_rate: float = 1.0,
    epochs: int = 100,
    seed: int = 42,
    *,
    variant: Literal[
        "clamped_output",
        "clamped_target",
        "error_output",
        "error_decay",
    ] = "clamped_output",
) -> np.ndarray:
    patterns = np.asarray(patterns, dtype=float)

    if patterns.ndim != 2 or 0 in patterns.shape:
        raise ValueError("Patterns must be a non-empty 2D array")

    if not np.isin(patterns, [-1, 1]).all():
        raise ValueError("Patterns must contain only -1 and 1")

    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Learning rate must be positive and finite")

    if (
        isinstance(epochs, (bool, np.bool_))
        or not isinstance(epochs, (int, np.integer))
        or epochs <= 0
    ):
        raise ValueError("Epochs must be a positive integer")

    variants = ("clamped_output", "clamped_target", "error_output", "error_decay")
    if variant not in variants:
        raise ValueError(f"Unknown Oja variant: {variant!r}; choose from {variants}")

    n_neurons = patterns.shape[1]
    rng = np.random.default_rng(seed)
    weights = np.zeros((n_neurons, n_neurons), dtype=float)
    eta = learning_rate / n_neurons

    with np.errstate(over="raise", invalid="raise"):
        for _ in range(epochs):
            for index in rng.permutation(len(patterns)):
                pattern = patterns[index]
                output = weights @ pattern
                error = pattern - output

                if variant == "clamped_output":
                    activity, decay = pattern, output
                elif variant == "clamped_target":
                    activity, decay = pattern, pattern
                elif variant == "error_output":
                    activity, decay = error, output
                else:
                    activity, decay = error, error

                weights += eta * (
                    np.outer(activity, pattern)
                    - decay[:, None] ** 2 * weights
                )

                np.fill_diagonal(weights, 0)

    if not np.isfinite(weights).all():
        raise FloatingPointError(
            "Training produced non-finite weights; reduce the learning rate"
        )

    return weights
