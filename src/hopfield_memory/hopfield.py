import numpy as np

from hopfield_memory.weights import FactorizedWeights


class HopfieldNetwork:
    def __init__(
        self,
        n_neurons: int,
        *,
        weights: np.ndarray | FactorizedWeights | None = None,
    ):
        if n_neurons <= 0:
            raise ValueError("Number of neurons must be positive")

        self.n_neurons = n_neurons
        if weights is None:
            self.weights = np.zeros((n_neurons, n_neurons), dtype=float)
            self.signal_tolerance = np.zeros(n_neurons, dtype=float)
        else:
            self.set_weights(weights)

    def set_weights(self, weights: np.ndarray | FactorizedWeights) -> None:
        if isinstance(weights, FactorizedWeights):
            if weights.shape != (self.n_neurons, self.n_neurons):
                raise ValueError("Invalid weight matrix shape")
            self.weights = weights.copy()
            self.signal_tolerance = self.weights.signal_tolerance
            return

        weights = np.asarray(weights, dtype=float)

        if weights.shape != (self.n_neurons, self.n_neurons):
            raise ValueError("Invalid weight matrix shape")

        if not np.isfinite(weights).all():
            raise ValueError("Weights must be finite")

        if not np.allclose(np.diag(weights), 0):
            raise ValueError("Weight matrix must have zero diagonal")

        self.weights = weights.copy()
        self.signal_tolerance = (
            np.finfo(float).eps
            * self.n_neurons
            * np.sum(np.abs(self.weights), axis=1)
        )

    def step_sync(self, state: np.ndarray) -> np.ndarray:
        signals = self.weights @ state

        return np.where(
            signals > self.signal_tolerance,
            1,
            np.where(signals < -self.signal_tolerance, -1, state),
        )

    def step_async(self, state: np.ndarray) -> np.ndarray:
        if isinstance(self.weights, FactorizedWeights):
            return self.weights.step_async(state)

        new_state = state.copy()

        for i in range(self.n_neurons):
            signal = self.weights[i] @ new_state

            if signal > self.signal_tolerance[i]:
                new_state[i] = 1
            elif signal < -self.signal_tolerance[i]:
                new_state[i] = -1

        return new_state

    def energy(self, state: np.ndarray) -> float:
        return float(-0.5 * state @ (self.weights @ state))

    def recall(
        self,
        initial_state: np.ndarray,
        mode: str = "async",
        max_steps: int = 100,
    ) -> tuple[list[np.ndarray], str]:
        if mode not in ("sync", "async"):
            raise ValueError("Mode must be 'sync' or 'async'")

        if max_steps <= 0:
            raise ValueError("max_steps must be positive")

        state = np.asarray(initial_state).copy()

        if state.shape != (self.n_neurons,):
            raise ValueError("Invalid state shape")

        if not np.isin(state, [-1, 1]).all():
            raise ValueError("State must contain only -1 and 1")

        history = [state.copy()]

        step_function = (
            self.step_sync if mode == "sync"
            else self.step_async
        )

        for _ in range(max_steps):
            new_state = step_function(state)
            history.append(new_state.copy())

            if np.array_equal(new_state, state):
                return history, "stable"

            if (
                mode == "sync"
                and len(history) >= 3
                and np.array_equal(new_state, history[-3])
            ):
                return history, "cycle_2"

            state = new_state

        return history, "max_steps"
