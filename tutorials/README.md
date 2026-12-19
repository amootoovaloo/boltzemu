# Tutorials

Start with `00_getting_started.ipynb`, which needs nothing but boltzemu (and `classy`, if installed, to compare
with CLASS) and runs in under a minute. It
covers cosmologies, P(k), distances, an angular power spectrum, `jit`/`vmap`/`grad` and the emulators'
ranges. The others go deeper, each checked against a reference, and save their figures in `figures/` next to
them. Run them from a clone of the repository:

```bash
uv sync --extra dev --extra class
uv run jupyter lab tutorials/
```

Three folders: `emulation/` builds P(k) (the emulators), `jaxccl/` turns it into observables (the CCL port), and
`inference/` uses their derivatives with respect to the cosmological parameters. Each notebook needs:

| Notebook | What it shows | Needs |
|---|---|---|
| `00_getting_started.ipynb` | a first tour | nothing more; with `classy`, also the comparison with CLASS |
| `emulation/01_growth.ipynb` | the growth networks: training on the growth equation alone, accuracy against the ODE | nothing more; checks the published networks in about a minute (`TRAIN = True` retrains, about 7 minutes) |
| `emulation/02_emulator.ipynb` | the ΛCDM emulator of CLASS's linear P(k): data, training, accuracy | the CLASS training sets in `data/` (`boltzemu-emulator transfer generate --model lcdm`) |
| `emulation/03_emulator_extensions.ipynb` | the same with massive neutrinos and dark energy (`nu`, `nu_w`, `nu_w0wa`) | the CLASS sets in `data/` for those models |
| `emulation/06_train_your_own.ipynb` | an emulator of your own: priors, design, spectra, training, saving, `Cosmology(transfer=...)` | `classy` (768 CLASS runs in parallel, kept after the first run; training about a minute) |
| `jaxccl/04_observables.ipynb` | distances, nonlinear P(k), angular spectra, correlation functions, a Fisher forecast | `classy` and `pyccl` (the references) |
| `jaxccl/05_ccl_comparison.ipynb` | spectra of one's own, baryons, CMB lensing, ISW, the halo model, covariances, against CCL | `pyccl` |
| `inference/07_derivatives.ipynb` | exact derivatives of P(k) and the shear C_ell with respect to all 8 parameters, against finite differences of CLASS and CLASS + CCL | `classy` and `pyccl` (about 1.5 minutes) |

Notebook 01 does not train by default. With `TRAIN = True` it trains the `lcdm` growth network and saves it to
a set of your own, `my-emulators/growth` next to the notebook. The published network is replaced only if you
also set `REPLACE_PUBLISHED = True`. To use your network:
`bp.Cosmology(..., growth=bp.emulator.load("/path/to/my-emulators/growth"))`.

`emulation/train_your_own.py` does what notebook 06 does from the command line (`--help` lists the options;
`--priors` takes a TOML file with your box).
