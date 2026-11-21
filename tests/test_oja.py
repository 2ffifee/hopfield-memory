import numpy as np
import pytest

from hopfield_memory.learning import oja_weights

def test_oja_weights_structure():
    patterns = np.array([
        [1, 1, -1, 1],
        [1, -1, 1, 1],
    ])

    weights = oja_weights(patterns, epochs=20)

    assert weights.shape == (4, 4)
    assert np.allclose(np.diag(weights), 0)
    assert np.isfinite(weights).all()

def test_oja_reproducibility():
    patterns = np.array([
        [1, -1, 1],
        [-1, 1, 1],
    ])

    first = oja_weights(patterns, seed=42)
    second = oja_weights(patterns, seed=42)

    np.testing.assert_allclose(first, second)

def test_oja_rejects_invalid_parameters():
    patterns = np.array([[1, -1, 1]])

    with pytest.raises(ValueError):
        oja_weights(patterns, learning_rate=0)

    with pytest.raises(ValueError):
        oja_weights(patterns, epochs=0)

    with pytest.raises(ValueError):
        oja_weights(np.array([[0, 1, -1]]))