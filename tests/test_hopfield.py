import numpy as np
import pytest

from hopfield_memory.hopfield import HopfieldNetwork
from hopfield_memory.learning import hebbian_weights


def test_hebbian_weights():
    patterns = np.array([
        [1, 1, -1],
        [1, -1, 1],
    ])

    expected = np.array([
        [0, 0, 0],
        [0, 0, -2 / 3],
        [0, -2 / 3, 0],
    ])

    np.testing.assert_allclose(hebbian_weights(patterns), expected)


def test_set_weights_validation():
    network = HopfieldNetwork(2)

    with pytest.raises(ValueError):
        network.set_weights(np.eye(2))

    weights = np.array([
        [0, 1],
        [0, 0],
    ])

    network.set_weights(weights)
    np.testing.assert_array_equal(network.weights, weights)


@pytest.mark.parametrize("scale", [1e-14, 1.0, 1e14])
@pytest.mark.parametrize("mode", ["sync", "async"])
def test_zero_signal_preserves_the_pixel_despite_rounding(scale, mode):
    network = HopfieldNetwork(4)
    weights = np.zeros((4, 4))
    weights[0, 1:] = [0.1, 0.2, -0.3]
    network.set_weights(weights * scale)
    state = np.array([-1, 1, 1, 1])

    history, status = network.recall(state, mode=mode)

    assert status == "stable"
    np.testing.assert_array_equal(history[-1], state)


def test_small_nonzero_signals_still_change_the_state():
    network = HopfieldNetwork(2)
    network.set_weights(np.array([[0, 1e-16], [1e-16, 0]]))

    np.testing.assert_array_equal(network.step_sync(np.array([1, -1])), [-1, 1])


def test_sync_two_cycle():
    network = HopfieldNetwork(2)
    network.set_weights(np.array([
        [0, 1],
        [1, 0],
    ]))

    history, status = network.recall(
        np.array([1, -1]),
        mode="sync",
    )

    assert status == "cycle_2"
    assert [state.tolist() for state in history] == [
        [1, -1],
        [-1, 1],
        [1, -1],
    ]


def test_async_energy_does_not_increase():
    network = HopfieldNetwork(2)
    network.set_weights(np.array([
        [0, 1],
        [1, 0],
    ]))

    history, status = network.recall(
        np.array([1, -1]),
        mode="async",
    )

    energies = [network.energy(state) for state in history]

    assert status == "stable"
    assert all(
        next_e <= prev_e
        for prev_e, next_e in zip(energies, energies[1:])
    )

    np.testing.assert_array_equal(history[-1], [-1, -1])


def test_hebb_recovers_single_noisy_pattern():
    patterns = np.array([[1, 1, 1, 1]])

    network = HopfieldNetwork(4)
    network.set_weights(hebbian_weights(patterns))

    history, status = network.recall(
        np.array([-1, 1, 1, 1])
    )

    assert status == "stable"
    np.testing.assert_array_equal(history[-1], patterns[0])
