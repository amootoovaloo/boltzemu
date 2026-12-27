<p align="center">
  <img src="docs/assets/banner.svg" alt="boltzemu" width="100%">
</p>

<p align="justify">
  <b>Differentiable cosmology in JAX</b>: neural emulators of the matter power spectrum, trained on CLASS, and the
  observables of the Core Cosmology Library built on them.
</p>

## Installation

boltzemu needs Python 3.11 or later. From a clone of the repository, with [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/Harry45/boltzemu
cd boltzemu
uv sync                  # or: pip install -e .
```

The optional dependencies (CLASS, CCL and the other references, a GPU build of JAX) are listed in the
[installation page](docs/installation.md).

## A first example

```python
import numpy as np
import boltzemu as bp

cosmo = bp.Cosmology(omega_cdm=0.12, omega_b=0.0224, h=0.67, n_s=0.965, sigma8=0.81,
                     transfer_function="emulator")

k = np.logspace(-4, 1, 200)                      # 1/Mpc
pk = cosmo.linear_matter_power(k, [1.0, 0.5])    # a = 1 and 0.5; Mpc^3, shape (2, 200)

z = np.linspace(0, 3, 300)                       # cosmic shear, with CCL's names
shear = bp.WeakLensingTracer(cosmo, dndz=(z, np.exp(-0.5 * ((z - 1.0) / 0.2) ** 2)))
cl = bp.angular_cl(cosmo, shear, shear, np.geomspace(10, 3000, 30))
```

Everything is written in JAX, so `jit`, `vmap` and `grad` apply to every parameter.

## Documentation

The guide, the tutorials and the API reference are in the documentation:

```bash
uv sync --extra docs
uv run mkdocs serve
```

The tutorials are also in [`tutorials/`](tutorials/), starting with `00_getting_started.ipynb`.

## Development

```bash
uv sync --extra dev --extra class                # CCL and CLASS, the references
uv run pytest -n 8                               # or -m "not slow" for the quick tests
uvx ruff check
```

## Licence

BSD 3-Clause; see [`LICENSE`](LICENSE).
