# KiDS-1000 cosmic shear with boltzemu and numpyro

The likelihood of the KiDS-1000 cosmic-shear band powers
([Asgari et al. 2021](https://arxiv.org/abs/2007.15633)), written in JAX and sampled with NUTS. It gives
$S_8 = 0.752 \pm 0.031$; the plots are on the
[KiDS-1000 page](https://amootoovaloo.github.io/boltzemu/examples/kids1000/) of the documentation.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/amootoovaloo/boltzemu/blob/main/examples/KiDS1000/notebooks/colab.ipynb)

The Colab notebook goes through the whole analysis on a free GPU, in a little over an hour: the data, a prediction, the
sampling and the result.

## 1. Get the data

Run the commands from `examples/KiDS1000`. If you use the data, please cite the papers listed on the
[KiDS-1000 release page](https://kids.strw.leidenuniv.nl/DR4/KiDS-1000_cosmicshear.php).

<details>
<summary><b>KiDS-1000 data</b> (17 MB), needed for everything</summary>

```bash
mkdir -p data
curl -L https://kids.strw.leidenuniv.nl/DR4/data_files/KiDS1000_cosmic_shear_data_release.tgz | tar xz -C data
release=data/KiDS1000_cosmis_shear_data_release  # spelled this way in the release
cp $release/data_fits/bp_*.fits data/
cp -R $release/chains_and_config_files/main_chains_iterative_covariance/bp/{chain,config} data/
```

</details>

<details>
<summary><b>Planck 2018 chains</b> (65 MB), only for <code>notebooks/posterior.ipynb</code></summary>

From the [Planck Legacy Archive](https://pla.esac.esa.int/):

```bash
mkdir -p data/planck
file=COM_CosmoParams_base-plikHM-TTTEEE-lowl-lowE_R3.00.zip
curl -L -o planck.zip "https://pla.esac.esa.int/pla/aio/product-action?COSMOLOGY.FILE_ID=$file"
planck=base/plikHM_TTTEEE_lowl_lowE/base_plikHM_TTTEEE_lowl_lowE
unzip -j planck.zip "${planck}_[1-4].txt" $planck.paramnames $planck.properties.ini -d data/planck
rm planck.zip
```

</details>

## 2. Run it

From the root of the repository:

```bash
uv sync --inexact --extra examples        # numpyro, astropy and getdist
cd examples/KiDS1000
uv run --no-sync python -m kids1000
```

This draws 10,000 samples in about 2.5 hours on a desktop computer, and saves them in `output/chain.npz`. An earlier run
is kept unless you pass `--overwrite`.

<details>
<summary><b>A quicker run</b>, about 50 minutes</summary>

Copy `configs/kids1000.toml` to `my-config.toml`, set `num_chains = 4` and `num_samples = 500` in the copy, and run:

```bash
uv run --no-sync python -m kids1000 --config my-config.toml
```

</details>

<details>
<summary><b>On an NVIDIA GPU</b> (Linux)</summary>

- Copy `configs/kids1000.toml` to `gpu.toml`.
- Set `chain_method = "vectorized"` in the copy: the chains then run together on the GPU.
- Run, from the root of the repository:

```bash
uv sync --inexact --extra gpu --extra examples
cd examples/KiDS1000
export BOLTZEMU_DEVICE=gpu                # stops with an error if there is no GPU
uv run --no-sync python -m kids1000 --config gpu.toml
```

Allow about 0.4 GB of GPU memory for each chain. boltzemu computes in double precision, for which data-centre GPUs
(V100, A100, H100) are the fastest.

</details>

## The files

| Path | Contents |
|:---|:---|
| `kids1000/` | the likelihood, the sampler and the figures of the data |
| `configs/kids1000.toml` | all the settings, the priors included |
| `inputs/` | the covariance of the shifts of the n(z) |
| `notebooks/` | the data and their fit, the posterior, the Fisher forecast, and the run on Google Colab |
| `tests/` | the tests, among them the log-likelihoods of the published chain |
| `montepython/` | the original likelihood, for reference |

## Differences from the published analysis

The nonlinear spectrum is HMcode-2020 instead of HMcode-2016. The linear one comes from boltzemu's
`wideprior` emulators, which cover the priors of KiDS-1000.
