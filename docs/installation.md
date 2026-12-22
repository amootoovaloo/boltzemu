# Installation

boltzemu needs Python 3.11 or later. From a clone of the repository, with [uv](https://docs.astral.sh/uv/):

```bash
uv sync                                  # the package
uv sync --extra dev --extra class        # with the references (CCL, CLASS), notebooks and tests
uv sync --extra gpu                      # on Linux with an NVIDIA GPU (CUDA 12)
uv sync --extra docs                     # to build this site: uv run mkdocs serve
```

| Extra | What it adds |
|---|---|
| `class` | `classy`, CLASS's Python wrapper: training data and the reference in tests and notebooks |
| `dev` | `pyccl` and `fast-pt` (references), `pytest`, `matplotlib`, Jupyter |
| `gpu` | `jax[cuda12]` |
| `docs` | MkDocs with the Material theme, `mkdocstrings`, `mkdocs-jupyter` |

CLASS is a reference only: boltzemu never calls it to compute a spectrum, as it is not differentiable.

The trained emulators are shipped with the package (`src/boltzemu/emulator/sets/default`). Training data (CLASS
runs) is written to `data/`, which is not part of the repository.

## Devices

`bp.set_device("cpu" | "gpu" | "auto")` chooses where JAX runs (default `"auto"`: the GPU if there is one),
`bp.on_device(...)` does it for one block, and `BOLTZEMU_DEVICE=cpu` does it without changing code.
Batch cosmologies with `jax.vmap`; `uv run python scripts/benchmark.py --device gpu --batch 1 64 1024 8192` times
it.

## Messages

Training, data generation and the command line report through Python's `logging`, under the `"boltzemu"` logger,
shown with rich. `bp.set_logging("DEBUG" | "INFO" | "WARNING" | None)` sets how much (also
`BOLTZEMU_LOG_LEVEL=off`), and `bp.set_logging(rich=False)` hands the messages to your own logging set-up.
