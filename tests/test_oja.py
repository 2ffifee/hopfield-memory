import numpy as np
import pytest

from hopfield_memory.learning import oja_weights


@pytest.mark.parametrize(
    "variant",
    ["clamped_output", "clamped_target", "error_output", "error_decay"],
)
def test_oja_first_step_stores_a_pattern_from_zero_weights(variant):
    weights = oja_weights(np.array([[1, -1, 1]]), epochs=1, variant=variant)
    expected = np.array([
        [0, -1 / 3, 1 / 3],
        [-1 / 3, 0, -1 / 3],
        [1 / 3, -1 / 3, 0],
    ])

    np.testing.assert_allclose(weights, expected)


def test_oja_uses_linear_response_only_in_the_decay_term():
    patterns = np.array([[1, 1, 1], [1, 1, -1]])
    weights = oja_weights(patterns, epochs=1, seed=42)
    expected = np.array([
        [0, 2 / 3, 0],
        [2 / 3, 0, 0],
        [4 / 81, 4 / 81, 0],
    ])

    np.testing.assert_allclose(weights, expected, atol=1e-15)


@pytest.mark.parametrize(
    "variant",
    ["clamped_output", "clamped_target", "error_output", "error_decay"],
)
def test_factorized_oja_matches_dense_training(variant):
    patterns = np.random.default_rng(7).choice([-1, 1], size=(3, 11))
    parameters = {"variant": variant, "epochs": 25, "learning_rate": 0.3}
    dense = oja_weights(patterns, **parameters)
    factorized = oja_weights(patterns, compact=True, **parameters)

    np.testing.assert_allclose(factorized.to_dense(), dense, atol=1e-12)
    np.testing.assert_array_equal(np.diag(factorized.to_dense()), 0)


@pytest.mark.parametrize(
    ("variant", "expected_weight"),
    [
        ("clamped_output", 0.1996),
        ("clamped_target", 0.19),
        ("error_output", 0.1796),
        ("error_decay", 0.1736),
    ],
)
def test_oja_variants_apply_their_respective_learning_and_decay_terms(
    variant, expected_weight
):
    weights = oja_weights(
        np.array([[1, 1, 1]]), learning_rate=0.3, epochs=2, variant=variant
    )
    expected = np.full((3, 3), expected_weight)
    np.fill_diagonal(expected, 0)

    np.testing.assert_allclose(weights, expected)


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


def test_oja_training_order_depends_on_seed():
    patterns = np.array([[1, 1, 1], [1, 1, -1]])
    first = oja_weights(patterns, epochs=1, seed=0)
    second = oja_weights(patterns, epochs=1, seed=42)

    assert not np.allclose(first, second)


def test_oja_rejects_invalid_parameters():
    patterns = np.array([[1, -1, 1]])

    with pytest.raises(ValueError):
        oja_weights(patterns, learning_rate=0)

    with pytest.raises(ValueError):
        oja_weights(patterns, epochs=0)

    with pytest.raises(ValueError):
        oja_weights(np.array([[0, 1, -1]]))

    with pytest.raises(ValueError):
        oja_weights(patterns, variant="unknown")
