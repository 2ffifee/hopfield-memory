from typing import Literal

import numpy as np

from hopfield_memory.weights import FactorizedWeights


OjaVariant = Literal[
    "clamped_output",
    "clamped_target",
    "error_output",
    "error_decay",
]


def hebbian_weights(
    patterns: np.ndarray,
    *,
    compact: bool = False,
) -> np.ndarray | FactorizedWeights:
    patterns = np.asarray(patterns, dtype=float)

    if patterns.ndim != 2 or 0 in patterns.shape:
        raise ValueError("Patterns must be a non-empty 2D array")

    if not np.isin(patterns, [-1, 1]).all():
        raise ValueError("Patterns must contain only -1 and 1")

    n_neurons = patterns.shape[1]

    if compact:
        return FactorizedWeights(patterns.T / n_neurons, patterns)

    weights = patterns.T @ patterns / n_neurons
    np.fill_diagonal(weights, 0)

    return weights


def oja_weights(
    patterns: np.ndarray,
    learning_rate: float = 1.0,
    epochs: int = 100,
    seed: int = 42,
    *,
    variant: OjaVariant = "clamped_output",
    compact: bool = False,
) -> np.ndarray | FactorizedWeights:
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
    eta = learning_rate / n_neurons

    if compact:
        return _oja_factorized(patterns, eta, epochs, rng, variant)

    weights = np.zeros((n_neurons, n_neurons), dtype=float)

    with np.errstate(over="raise", invalid="raise"):
        for _ in range(epochs):
            for index in rng.permutation(len(patterns)):
                pattern = patterns[index]
                output = weights @ pattern
                activity, decay = _oja_terms(pattern, output, variant)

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


def _oja_terms(
    pattern: np.ndarray,
    output: np.ndarray,
    variant: OjaVariant,
) -> tuple[np.ndarray, np.ndarray]:
    if variant == "clamped_output":
        return pattern, output
    if variant == "clamped_target":
        return pattern, pattern

    error = pattern - output
    return error, output if variant == "error_output" else error


def _oja_factorized(
    patterns: np.ndarray,
    eta: float,
    epochs: int,
    rng: np.random.Generator,
    variant: OjaVariant,
) -> FactorizedWeights:
    n_patterns, n_neurons = patterns.shape
    coefficients = np.zeros((n_neurons, n_patterns))
    gram = patterns @ patterns.T

    with np.errstate(over="raise", invalid="raise"):
        for _ in range(epochs):
            for index in rng.permutation(n_patterns):
                pattern = patterns[index]
                diagonal = np.einsum("ij,ji->i", coefficients, patterns)
                output = coefficients @ gram[:, index] - diagonal * pattern
                activity, decay = _oja_terms(pattern, output, variant)
                coefficients *= 1 - eta * decay[:, None] ** 2
                coefficients[:, index] += eta * activity

    return FactorizedWeights(coefficients, patterns)
