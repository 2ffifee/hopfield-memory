# Hopfield memory

Bipolar associative memory with Hebbian learning, four Oja-rule-based variants, and synchronous/asynchronous recall. Experiments cover pattern stability, noise recovery, similarity, random inputs, oscillations, and 200×300 photographs.

## Setup

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run from the cloned repository root:

```bash
uv sync --locked
```

This creates `.venv`, installs the project and locked dependencies, and uses Python 3.12 as specified in `.python-version`.

## Notebooks

To run the experiments open `notebooks/experiments.ipynb` and run all cells in order. Main parameters are in the first code cell. A full run takes a few minutes. `notebooks/eda.ipynb` provides a separate overview of the supplied datasets.



## Export figures

```bash
uv run --locked python scripts/export_figures.py
```

This reruns the experiment notebook and writes PNG/PDF figures, HTML tables, and numerical results to `artifacts/report/`. Open `artifacts/report/index.html` to browse them. Use `--output PATH` to change the destination.

## Project layout

- `src/hopfield_memory/learning.py`: Hebbian and Oja weight updates.
- `src/hopfield_memory/hopfield.py`: state updates, recall history, and energy.
- `src/hopfield_memory/weights.py`: exact compact weights for large images.
- `src/hopfield_memory/data.py`: CSV loading.
- `notebooks/`: data inspection and experiments.
- `data/projekt2/`: supplied patterns; `data/cats/`: photographs and source credits.
- `scripts/export_figures.py`: figure and result export.
- `tests/`: algorithm tests, run with `uv run --locked pytest`.
- [SN_P2_Hopfield_raport.pdf](SN_P2_Hopfield_raport.pdf): report in Polish.
