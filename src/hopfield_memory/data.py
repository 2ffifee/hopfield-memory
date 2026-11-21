from pathlib import Path

import numpy as np


def load_dataset(path: str | Path) -> np.ndarray:
    patterns = np.loadtxt(
        path,
        delimiter=",",
        dtype=np.int8,
        ndmin=2,
    )

    if not np.isin(patterns, [-1, 1]).all():
        raise ValueError("Patterns must contain only -1 and 1")

    return patterns