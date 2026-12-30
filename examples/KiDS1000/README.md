# KiDS-1000 cosmic shear with boltzemu and numpyro

The likelihood of the KiDS-1000 cosmic-shear band powers
([Asgari et al. 2021](https://arxiv.org/abs/2007.15633)), written in JAX and sampled with NUTS. The results are on the
[KiDS-1000 page](https://amootoovaloo.github.io/boltzemu/examples/kids1000/) of the documentation.

## Get the data

From `examples/KiDS1000`, download the public
[KiDS-1000 release](https://kids.strw.leidenuniv.nl/DR4/KiDS-1000_cosmicshear.php) (17 MB):

```bash
mkdir -p data
curl -L https://kids.strw.leidenuniv.nl/DR4/data_files/KiDS1000_cosmic_shear_data_release.tgz | tar xz -C data
release=data/KiDS1000_cosmis_shear_data_release  # spelled this way in the release
cp $release/data_fits/bp_*.fits data/
cp -R $release/chains_and_config_files/main_chains_iterative_covariance/bp/{chain,config} data/
```

If you use the data, please cite the papers listed on that page.

`notebooks/posterior.ipynb` also needs the [Planck 2018 chains](https://pla.esac.esa.int/) (65 MB):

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

This draws 10,000 samples in about 2.5 hours on a 28-core desktop, and saves them in `output/chain.npz`. For a quicker
run, copy `configs/kids1000.toml`, set `num_chains = 4` and `num_samples = 500`, and pass `--config my-config.toml`: it
takes about 50 minutes. An earlier run is kept unless you pass `--overwrite`.

## The files

| | |
|---|---|
| `kids1000/` | the likelihood and the sampler |
| `configs/kids1000.toml` | all the settings, the priors included |
| `inputs/` | the covariance of the shifts of the n(z) |
| `notebooks/` | the posterior, and the Fisher forecast |
| `tests/` | the tests, among them the log-likelihoods of the published chain |
| `montepython/` | the original likelihood, for reference |

Two choices differ from the published analysis: the nonlinear spectrum is HMcode-2020 instead of HMcode-2016, and the
linear one comes from boltzemu's `wideprior` emulators, which cover the priors of KiDS-1000.
