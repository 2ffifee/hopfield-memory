import numpy as np


class FactorizedWeights:
    def __init__(self, coefficients: np.ndarray, patterns: np.ndarray):
        self.coefficients = np.array(coefficients, dtype=float, copy=True)
        self.patterns = np.array(patterns, dtype=float, copy=True)

        if self.coefficients.ndim != 2 or self.patterns.ndim != 2:
            raise ValueError("Weight factors must be matrices")
        if self.coefficients.shape != self.patterns.T.shape:
            raise ValueError("Weight factors have incompatible shapes")
        if not np.isfinite(self.coefficients).all() or not np.isfinite(self.patterns).all():
            raise ValueError("Weight factors must be finite")

        n_neurons = self.coefficients.shape[0]
        self.shape = (n_neurons, n_neurons)
        self.diagonal = np.einsum("ij,ji->i", self.coefficients, self.patterns)
        column_patterns, counts = np.unique(
            self.patterns.T, axis=0, return_counts=True
        )
        row_magnitudes = np.empty(n_neurons)
        block_size = max(1, 1_000_000 // len(column_patterns))
        for start in range(0, n_neurons, block_size):
            stop = min(start + block_size, n_neurons)
            values = self.coefficients[start:stop] @ column_patterns.T
            row_magnitudes[start:stop] = np.abs(values) @ counts
        row_magnitudes = np.maximum(row_magnitudes - np.abs(self.diagonal), 0)
        self.signal_tolerance = np.finfo(float).eps * n_neurons * row_magnitudes

    @property
    def nbytes(self) -> int:
        return sum(
            array.nbytes
            for array in (
                self.coefficients,
                self.patterns,
                self.diagonal,
                self.signal_tolerance,
            )
        )

    def __matmul__(self, states: np.ndarray) -> np.ndarray:
        diagonal = self.diagonal if states.ndim == 1 else self.diagonal[:, None]
        return self.coefficients @ (self.patterns @ states) - diagonal * states

    def copy(self) -> "FactorizedWeights":
        return FactorizedWeights(self.coefficients, self.patterns)

    def to_dense(self) -> np.ndarray:
        weights = self.coefficients @ self.patterns
        np.fill_diagonal(weights, 0)
        return weights

    def step_async(self, state: np.ndarray) -> np.ndarray:
        state = state.copy()
        projection = self.patterns @ state

        for i in range(len(state)):
            signal = self.coefficients[i] @ projection - self.diagonal[i] * state[i]
            if signal > self.signal_tolerance[i]:
                value = 1
            elif signal < -self.signal_tolerance[i]:
                value = -1
            else:
                value = state[i]

            change = value - state[i]
            if change:
                projection += self.patterns[:, i] * change
                state[i] = value

        return state
