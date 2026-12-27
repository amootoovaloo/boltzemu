# Installation

boltzemu needs Python 3.11 or later. It is installed from a clone of the repository, with
[uv](https://docs.astral.sh/uv/) or with pip:

```bash
git clone https://github.com/Harry45/boltzemu
cd boltzemu
```

=== "uv"

    ```bash
    uv sync
    ```

=== "pip"

    ```bash
    python -m venv .venv && source .venv/bin/activate
    pip install -e .
    ```

This is all boltzemu needs: JAX, Equinox, NumPy, SciPy and the trained emulators, which are shipped with the package.
Every cosmology, power spectrum and observable of the guide and the API reference works with it.

## Optional dependencies

The extras add the references boltzemu is checked against, the packages that hold the data of some of CCL's
emulators, a GPU build of JAX, and the tools that build this site. Several can be combined.

=== "uv"

    ```bash
    uv sync --extra class                        # CLASS
    uv sync --extra dev --extra class            # everything the tests and tutorials use
    uv sync --extra gpu                          # NVIDIA GPU (Linux, CUDA 12)
    uv sync --extra docs                         # this site
    ```

=== "pip"

    ```bash
    pip install -e ".[class]"
    pip install -e ".[dev,class]"
    pip install -e ".[gpu]"
    pip install -e ".[docs]"
    ```

| Extra | Packages | What for |
|---|---|---|
| `class` | `classy` | CLASS, the reference of the emulators; it also computes the training sets |
| `gpu` | `jax[cuda12]` | JAX on an NVIDIA GPU |
| `docs` | `mkdocs-material`, `mkdocstrings[python]`, `mkdocs-jupyter` | building this site |
| `dev` | see below | the tests and the tutorials |

The `dev` extra holds:

| Package | What for |
|---|---|
| `pytest`, `pytest-xdist` | the tests, in parallel |
| `matplotlib`, `jupyter`, `ipykernel`, `nbclient` | the tutorials |
| `pyccl` (3.3.6 or later) | CCL, the reference of the observables |
| `camb` | CCL's HMcode-2020, the reference of boltzemu's |
| `fast-pt` | the reference of the Eulerian perturbation theory |
| `velocileptors` | the reference of the Lagrangian perturbation theory |
| `miratitanhmfemulator` | the data of the Mira-Titan mass function (`MassFuncBocquet20`) |
| `dark-emulator` | the data of the Dark Emulator's mass function (`MassFuncNishimichi19`) |
| `baccoemu` | the reference of Baccoemu's emulators |

CLASS is a reference only: boltzemu never calls it to compute a spectrum, as it is not differentiable. CCL's own
CLASS (`transfer_function="boltzmann_class"` in pyccl) needs `classy` as well, which pyccl does not install.

## Data of CCL's emulators

Three of CCL's emulators read data that are not part of boltzemu. The packages that hold them are needed only for
these models; boltzemu reads their files and does not call their code.

| Model | Data from | Installed with |
|---|---|---|
| `CosmicEmu` (Mira-Titan II, IV) | pyccl's `emulators/data` | `pip install pyccl` |
| `MassFuncBocquet20` | the Mira-Titan emulator | `pip install MiraTitanHMFemulator` |
| `MassFuncNishimichi19` | the Dark Emulator | `pip install dark_emulator` |

Baccoemu's networks (`BaccoemuLinear`, `BaccoemuNonlinear`, `BaccoemuBaryons`, `BaccoLbiasCalculator`) are read
from the installed `baccoemu` package if it holds them. Otherwise boltzemu downloads them once from bacco.dipc.org
into `~/.cache/boltzemu/baccoemu` (or `$XDG_CACHE_HOME/boltzemu/baccoemu`), over HTTPS with the certificate
checked, and unpacks them with Python's safe archive filter.

!!! warning "Baccoemu's own download"
    The `baccoemu` package, when it downloads its networks itself, switches off certificate checks for the whole
    Python process. Let boltzemu fetch them instead: creating any of the models above is enough.

## What each tutorial needs

| Tutorials | Needs |
|---|---|
| [Getting started](tutorials/00_getting_started.ipynb) | nothing more; with `classy`, the comparison with CLASS |
| [Emulation 01, 02](tutorials/emulation/01_emulator.ipynb) | the CLASS runs of the default set in `data/sets/default/` (`boltzemu-emulator set build`) |
| [Emulation 03, 04](tutorials/emulation/03_train_your_own.ipynb) | `class` |
| [Emulation 05](tutorials/emulation/05_neutrino_masses.ipynb), [Observables 01](tutorials/jaxccl/01_observables.ipynb) | `class`, `dev` |
| Observables 02 to 13, inference | `dev` (some compare with CCL run with CLASS: `class`) |
| CCL's examples (`tutorials/cclx`) | `dev` and `class` (CCL is run with CLASS) |
| [Checks](tutorials/checks/01_against_class.ipynb) | `class`, `dev` |

## Devices

JAX runs on the GPU if there is one. To choose:

| | |
|---|---|
| `bp.set_device("cpu")` | everywhere from now on (also `"gpu"`, or `"auto"`, the default) |
| `with bp.on_device("cpu"):` | for one block |
| `BOLTZEMU_DEVICE=cpu` | without changing the code |

Batches of cosmologies go through `jax.vmap`. To time them:

```bash
uv run python scripts/benchmark.py --device gpu --batch 1 64 1024 8192
```

## Messages

Training, data generation and the command line report through Python's `logging`, under the `"boltzemu"` logger,
shown with rich.

| | |
|---|---|
| `bp.set_logging("WARNING")` | how much is shown (also `"DEBUG"`, `"INFO"`, or `None` for nothing) |
| `BOLTZEMU_LOG_LEVEL=off` | the same, without changing the code |
| `bp.set_logging(rich=False)` | hands the messages to your own logging set-up |
