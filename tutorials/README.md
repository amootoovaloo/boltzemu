# Tutorials

Start with [Getting started](00_getting_started.ipynb): it needs only boltzemu (and `classy`, to compare with
CLASS) and runs in under a minute. The others go deeper, each checked against a reference. Run them from a clone of the
repository:

```bash
uv sync --extra dev --extra class
uv run jupyter lab tutorials/
```

[Installation](../installation.md) lists every extra, with its pip equivalent.

The tutorials are grouped by what you want to do. Each lists what it needs beyond boltzemu. The
[API reference](../api/index.md) describes every function they call, and the [glossary](../guide/glossary.md)
explains the terms.

## Start here

| Notebook | What it shows | Needs |
|---|---|---|
| [Getting started](00_getting_started.ipynb) | a first tour | nothing more; with `classy`, also the comparison with CLASS |

## CCL's examples

CCL's own example notebooks, from its [CCLX repository](https://github.com/LSSTDESC/CCLX), run on boltzemu with only
their imports changed. Each step is followed by the same calls with CCL, and each figure draws both codes' results:
distances, matter power spectra, angular spectra and correlations, generalized tracers, mass functions, halo
profiles, halo-model spectra, the halo model of alignments, perturbation theory, baryonic effects, the calculator
mode, angular spectra beyond Limber and modified gravity. They need `pyccl` and `classy`.

## Accuracy and speed

[Against CLASS](checks/01_against_class.ipynb): the emulators' accuracy and speed. [Against
CCL](checks/02_against_ccl.ipynb): every function's accuracy, CCL's own tests and benchmarks run on boltzemu, and the
speed of both codes. They need `classy` and `pyccl`.

## Emulators

How boltzemu computes the linear power spectrum, and how to build emulators of your own.

| Notebook | What it shows | Needs |
|---|---|---|
| [01 · The ΛCDM emulator](emulation/01_emulator.ipynb) | the ΛCDM emulator of CLASS's linear $P(k)$: data, training, accuracy | the default set's CLASS runs in `data/sets/default/` (`boltzemu-emulator set build`) |
| [02 · Neutrinos and dark energy](emulation/02_emulator_extensions.ipynb) | the same with massive neutrinos and dark energy (`nu`, `nu_w`, `nu_w0wa`) | the default set's CLASS runs for those models |
| [03 · Build your own set](emulation/03_train_your_own.ipynb) | a set of your own, built as a whole (base emulators and every correction, checked against CLASS); and an emulator of $P(k)$ itself, recording its physics | `classy` (about 1,700 CLASS runs in parallel, kept after the first run; a few minutes) |
| [04 · Beyond the training set](emulation/04_beyond_the_training_set.ipynb) | curvature, $N_\mathrm{eff}$, $T_\mathrm{CMB}$ and neutrino hierarchies: $P(k)$, distances, CMB lensing and derivatives, against CLASS | `classy` (about a minute) |
| [05 · Neutrino masses](emulation/05_neutrino_masses.ipynb) | the masses as CCL takes them (splits, lists), side by side with CCL against CLASS: background, growth, linear and nonlinear $P(k)$; how the corrections are made; the derivative in $\sum m_\nu$ | `classy` and `pyccl` (a few minutes) |

## Observables

What boltzemu adds to CCL's examples: more observables, their physics, speed and derivatives.

| Notebook | What it shows | Needs |
|---|---|---|
| [01 · Lensing and covariances](observables/01_ccl_comparison.ipynb) | CMB lensing, ISW, the non-Gaussian covariances and smaller functions, against CCL | `pyccl` |
| [02 · Hot gas and dust](observables/02_gas_dust_alignments.ipynb) | thermal SZ and the cosmic infrared background in the halo model, against CCL, and their derivatives | `pyccl` (about a minute) |
| [03 · Modified gravity](observables/03_modified_gravity.ipynb) | $\mu$-$\Sigma$ modified gravity: the physics, and the derivatives of the shear spectrum | nothing more (under a minute) |
| [04 · Beyond Limber](observables/04_beyond_limber.ipynb) | angular spectra without the Limber approximation: where it matters, speed and derivatives | `pyccl` (under a minute) |
| [05 · Perturbation theory](observables/05_perturbation_theory.ipynb) | nonlinear galaxy bias and TATT intrinsic alignments at one loop: the physics, speed and derivatives | nothing more (under a minute) |
| [06 · Clusters](observables/06_clusters.ipynb) | cluster counts, lensing by one halo, and the trispectrum of one to four halos in the shear covariance, against CCL | `pyccl` (under a minute) |
| [07 · The emulators in CCL](observables/07_emulators_in_ccl.ipynb) | the same cosmology in pyccl (`bp.to_ccl`), and pyccl running on the emulators (`bp.ccl_calculator`) | `pyccl` and `classy` (under a minute) |
| [08 · HMcode-2020](observables/08_hmcode.ipynb) | HMcode-2020 in JAX, with CCL's options and its baryonic feedback, against CCL with CAMB | `pyccl` and `camb` (a few minutes) |
| [09 · CCL's other ways in](observables/09_ccl_conveniences.ipynb) | the analytic transfer functions, derivatives through tabulated spectra, CCL's conveniences | `pyccl` (under a minute) |
| [10 · Mira-Titan emulators](observables/10_mira_titan.ipynb) | CosmicEmu and the Mira-Titan mass function, against CCL | `pyccl` and `miratitanhmfemulator` |
| [11 · Lagrangian PT](observables/11_lagrangian_pt.ipynb) | the twelve spectra of Lagrangian PT, against velocileptors, and their derivatives | `pyccl` and `velocileptors` |
| [12 · Baccoemu, Dark Emulator](observables/12_baccoemu_dark_emulator.ipynb) | Baccoemu's spectra and hybrid bias, and the Dark Emulator's mass function, against CCL | `pyccl`, `baccoemu` and `dark-emulator` |

## Inference

Derivatives with respect to the cosmological parameters, and what they are for.

| Notebook | What it shows | Needs |
|---|---|---|
| [01 · Derivatives](inference/01_derivatives.ipynb) | exact derivatives of $P(k)$ and the shear $C_\ell$ with respect to all 8 parameters, against finite differences of CLASS and CLASS + CCL | `classy` and `pyccl` (about 1.5 minutes) |
| [02 · Fisher forecast](inference/02_fisher_forecast.ipynb) | a 3×2pt Fisher forecast with nonlinear bias, TATT alignments and exact low multipoles, and what a simpler model would get wrong | nothing more (under a minute) |

`emulation/train_your_own.py` does what `emulation/03` does from the command line (`--help` lists the options;
`--priors` takes a TOML file with your box).
