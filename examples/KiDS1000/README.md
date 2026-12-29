# KiDS-1000 cosmic shear with boltzemu and numpyro

The likelihood of the KiDS-1000 cosmic-shear band powers
([Asgari et al. 2021](https://arxiv.org/abs/2007.15633)), written in JAX. It gives the log-likelihood and its
derivatives with respect to every parameter, so numpyro can sample the posterior with NUTS. It needs neither
MontePython, CLASS, CosmoSIS nor KCAP.

## Get the data

The data are the public
[KiDS-1000 cosmic-shear release](https://kids.strw.leidenuniv.nl/DR4/KiDS-1000_cosmicshear.php) (17 MB). From
`examples/KiDS1000`, this puts the band powers and the published chain in `data/`, which git ignores:

```bash
mkdir -p data
curl -L https://kids.strw.leidenuniv.nl/DR4/data_files/KiDS1000_cosmic_shear_data_release.tgz | tar xz -C data
release=data/KiDS1000_cosmis_shear_data_release  # spelled this way in the release
cp $release/data_fits/bp_*.fits data/
cp -R $release/chains_and_config_files/main_chains_iterative_covariance/bp/{chain,config} data/
```

The likelihood needs the band powers alone; the tests also use the chain. If you use the data, please cite the papers
listed on that page.

`notebooks/posterior.ipynb` also compares with the public
[Planck 2018 chains](https://pla.esac.esa.int/) (65 MB, of which 37 MB are kept in `data/planck/`):

```bash
mkdir -p data/planck
file=COM_CosmoParams_base-plikHM-TTTEEE-lowl-lowE_R3.00.zip
curl -L -o planck.zip "https://pla.esac.esa.int/pla/aio/product-action?COSMOLOGY.FILE_ID=$file"
planck=base/plikHM_TTTEEE_lowl_lowE/base_plikHM_TTTEEE_lowl_lowE
unzip -j planck.zip "${planck}_[1-4].txt" $planck.paramnames $planck.properties.ini -d data/planck
rm planck.zip
```

## Run it

From the root of the repository:

```bash
uv sync --inexact --extra examples        # numpyro, astropy and getdist
cd examples/KiDS1000
uv run --no-sync python -m kids1000
```

The run draws 10,000 samples, in 10 parallel chains of 1,000 after 200 warm-up steps each. It takes about 2.5 hours on
a 28-core desktop. For a quicker one, set `num_chains = 4` and `num_samples = 500` in a copy of the settings: 2,000
samples in about 50 minutes, which give the same means and errors with less smooth contours.

The terminal shows a bar for the warm-up and one for the sampling, then a table of the results. When the output goes to
a file, or with `--no-progress`, the log tells the progress every 10% instead. The whole log is also kept next to the
chains, in `output/chain.log`.

The chains go to `output/chain.npz`, one array per parameter, of shape (chains, samples), with the settings
that made them as JSON (`settings`). An earlier run is kept unless you pass `--overwrite`. All settings are in
`configs/kids1000.toml`; to change them, copy the file and pass
`--config my-config.toml`. The relative paths in it start at `examples/KiDS1000`, wherever you keep the copy.

To call the likelihood yourself:

```python
import equinox as eqx
import jax

from kids1000.config import load_config
from kids1000.likelihood import KiDSLikelihood
from kids1000.theory import Parameters

likelihood = KiDSLikelihood.from_config(load_config())
parameters = Parameters(omega_cdm=0.12, omega_b=0.0224, h=0.70, n_s=0.97, S8=0.76)
eqx.filter_jit(likelihood.log_likelihood)(parameters)
eqx.filter_jit(jax.grad(likelihood.log_likelihood))(parameters)
```

## The files

| | |
|---|---|
| `kids1000/` | the likelihood and the sampler, a Python package |
| `configs/kids1000.toml` | the settings of the analysis |
| `inputs/shift_covariance.txt` | the covariance of the n(z) shifts, recovered from the published chain |
| `notebooks/fisher.ipynb` | the constraints on every parameter, from the Fisher matrix |
| `notebooks/posterior.ipynb` | the posterior from the chains, next to the Fisher forecast, and S8 against Omega_m with Planck |
| `tests/` | the tests |
| `montepython/` | the original likelihood, for reference |
| `data/`, `output/` | the data and the chains (not in git) |

The modules of `kids1000/`:

| Module | What it does |
|---|---|
| `config.py` | the pydantic classes that check the settings |
| `data.py` | the FITS file and the scale cuts |
| `redshifts.py` | the n(z), shifted by their calibration uncertainties |
| `band_powers.py` | the matrix from angular spectra to band powers, computed once |
| `theory.py` | the prediction: parameters to cosmology, angular spectra and band powers |
| `likelihood.py` | the data against the prediction: the log-likelihood |
| `priors.py` | the priors: sampled, and checked against the emulators |
| `fisher.py` | the Fisher matrix, from exact derivatives |
| `model.py`, `sample.py` | the numpyro model, and the NUTS run |
| `report.py` | the log, the progress of the chains and the table of the results |
| `__main__.py` | the command, `python -m kids1000` |

## The priors and the emulators

The priors of KiDS-1000 are wider than the training box of boltzemu's default emulators, `narrowprior`. This analysis
uses the other set that comes with boltzemu, `wideprior`, so there is nothing to build. Its emulator for LCDM with
massive neutrinos, the one needed here, is within 0.13% of CLASS over 32 cosmologies drawn from its priors.

| | KiDS-1000 | `narrowprior` | `wideprior` |
|---|---|---|---|
| omega_cdm | 0.051 to 0.255 | 0.096 to 0.144 | 0.046 to 0.259 |
| omega_b | 0.019 to 0.026 | 0.0195 to 0.0255 | 0.0189 to 0.0261 |

A prior that reaches outside the emulators' box is refused before sampling starts. Narrowing the priors to fit
`narrowprior` **changes the result:** they would hold 31% of the published posterior, with S8 = 0.765 ± 0.019, against
0.751 ± 0.027 for the whole chain.

## What differs from the original

| | Original (`montepython/`) | Here |
|---|---|---|
| Nonlinear spectrum | HMcode-2016, feedback parameter `c_min` | HMcode-2020, `log10_T_AGN` |
| Linear spectrum | CLASS | boltzemu's emulators of CLASS |
| Band powers, scale cuts | KCAP's compiled modules | `band_powers.py`, `data.py` |
| Shifts of the n(z) | n(z + D_z) | n(z - dz), as in the published chain: the prior means change sign |
| Lowest multipole of the spectra | 1 | 2 (shear has no lower one) |

Not carried over: halofit with the OWLS baryon fits (`A_bary`), and the linear spectrum for the intrinsic alignments,
which the fiducial analysis does not use.

## Checked against the published chain

With the matter spectrum of the published analysis (HMcode-2016, from CAMB) in place of HMcode-2020, the
log-likelihood agrees with the published one within 0.09 at 16 points of the published chains, with sigma8 from 0.56
to 1.04. Eight of them are in the tests:

```bash
uv run --no-sync python -m pytest examples/KiDS1000/tests
```
