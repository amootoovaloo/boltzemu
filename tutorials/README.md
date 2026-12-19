# Tutorials

Notebooks that show boltzemu at work, each checked against a reference. Each saves its figures in
`figures/` next to it. Run them from a clone of the repository:

```bash
uv sync --extra dev --extra class
uv run jupyter lab tutorials/
```

The folders mirror the package. Each notebook needs:

| Notebook | What it shows | Needs |
|---|---|---|
| `emulation/01_growth.ipynb` | the growth networks: training on the growth equation alone, accuracy against the ODE | nothing more; training takes minutes on a CPU |
| `emulation/02_emulator.ipynb` | the ΛCDM emulator of CLASS's linear P(k): data, training, accuracy | the CLASS training sets in `data/` (`boltzemu-emulator transfer generate --model lcdm`) |
| `emulation/03_emulator_extensions.ipynb` | the same with massive neutrinos and dark energy (`nu`, `nu_w`, `nu_w0wa`) | the CLASS sets in `data/` for those models |
| `jaxccl/04_observables.ipynb` | distances, nonlinear P(k), angular spectra, correlation functions, a Fisher forecast | `classy` and `pyccl` (the references) |
| `jaxccl/05_ccl_comparison.ipynb` | spectra of one's own, baryons, CMB lensing, ISW, the halo model, covariances, against CCL | `pyccl` |

Notebook 01 saves the `lcdm` growth network it trains over the published one in `emulator/sets/default`. Before
you run it, change `save_growth(network, config, overwrite_default=True)` to
`save_growth(network, config, folder="my-emulators/growth")`. This keeps your own set elsewhere: load it with
`bp.emulator.load("/path/to/my-emulators/growth")`, or put its parent folder in `BOLTZEMU_EMULATORS` and load
`"my-emulators/growth"`.
