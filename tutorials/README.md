# Tutorials

Start with `00_getting_started.ipynb`, which needs nothing but boltzemu (and `classy`, if installed, to compare
with CLASS) and runs in under a minute. It
covers cosmologies, $P(k)$, distances, an angular power spectrum, `jit`/`vmap`/`grad` and the emulators'
ranges. The others go deeper, each checked against a reference, and save their figures in `figures/` next to
them. Run them from a clone of the repository:

```bash
uv sync --extra dev --extra class
uv run jupyter lab tutorials/
```

[Installation](../installation.md) lists every extra, with its pip equivalent.

Notebooks are numbered within each folder. Three folders: `emulation/` builds $P(k)$ (the emulators), `jaxccl/` turns it into observables (the CCL port), and
`inference/` uses their derivatives with respect to the cosmological parameters. Each notebook needs:

| Notebook | What it shows | Needs |
|---|---|---|
| [Getting started](00_getting_started.ipynb) | a first tour | nothing more; with `classy`, also the comparison with CLASS |
| [Emulation 01 · The ΛCDM emulator](emulation/01_emulator.ipynb) | the ΛCDM emulator of CLASS's linear $P(k)$: data, training, accuracy | the default set's CLASS runs in `data/sets/default/` (`boltzemu-emulator set build`) |
| [Emulation 02 · Neutrinos and dark energy](emulation/02_emulator_extensions.ipynb) | the same with massive neutrinos and dark energy (`nu`, `nu_w`, `nu_w0wa`) | the default set's CLASS runs for those models |
| [Emulation 03 · Build your own set](emulation/03_train_your_own.ipynb) | a set of your own, built as a whole (base emulators and every correction, checked against CLASS); and an emulator of $P(k)$ itself, recording its physics | `classy` (about 1,700 CLASS runs in parallel, kept after the first run; a few minutes) |
| [Emulation 04 · Beyond the training set](emulation/04_beyond_the_training_set.ipynb) | curvature, $N_\mathrm{eff}$, $T_\mathrm{CMB}$ and neutrino hierarchies: $P(k)$, distances, CMB lensing and derivatives, against CLASS | `classy` (about a minute) |
| [Emulation 05 · Neutrino masses](emulation/05_neutrino_masses.ipynb) | the masses as CCL takes them (splits, lists), side by side with CCL against CLASS: background, growth, linear and nonlinear $P(k)$; how the corrections are made; the derivative in $\sum m_\nu$ | `classy` and `pyccl` (a few minutes) |
| [Observables 01 · Observables](jaxccl/01_observables.ipynb) | distances, nonlinear $P(k)$, angular spectra, correlation functions | `classy` and `pyccl` (the references) |
| [Observables 02 · Against CCL](jaxccl/02_ccl_comparison.ipynb) | spectra of one's own, baryons, CMB lensing, ISW, the halo model, covariances, against CCL | `pyccl` |
| [Observables 03 · Gas, dust and alignments](jaxccl/03_gas_dust_alignments.ipynb) | thermal SZ, the cosmic infrared background and satellite alignments in the halo model, against CCL | `pyccl` (about a minute) |
| [Observables 04 · Modified gravity](jaxccl/04_modified_gravity.ipynb) | $\mu$-$\Sigma$ modified gravity: growth, cosmic shear and CMB lensing, against CCL | `pyccl` (under a minute) |
| [Observables 05 · Beyond Limber](jaxccl/05_beyond_limber.ipynb) | angular spectra without the Limber approximation: where it matters, against CCL | `pyccl` (under a minute) |
| [Observables 06 · Perturbation theory](jaxccl/06_perturbation_theory.ipynb) | nonlinear galaxy bias and TATT intrinsic alignments at one loop, against CCL | `pyccl` and `fast-pt` (under a minute) |
| [Observables 07 · Clusters](jaxccl/07_clusters.ipynb) | cluster counts, lensing by one halo, and the trispectrum of one to four halos in the shear covariance, against CCL | `pyccl` (under a minute) |
| [Observables 08 · The emulators in CCL](jaxccl/08_emulators_in_ccl.ipynb) | the same cosmology in pyccl (`bp.to_ccl`), and pyccl running on the emulators (`bp.ccl_calculator`) | `pyccl` and `classy` (under a minute) |
| [Observables 09 · HMcode-2020](jaxccl/09_hmcode.ipynb) | HMcode-2020 in JAX, with CCL's options and its baryonic feedback, against CCL with CAMB | `pyccl` and `camb` (a few minutes) |
| [Observables 10 · CCL's other ways in](jaxccl/10_ccl_conveniences.ipynb) | the analytic transfer functions, the calculator's own tables, CCL's conveniences | `pyccl` (under a minute) |
| [Observables 11 · The Mira-Titan emulators](jaxccl/11_mira_titan.ipynb) | CosmicEmu and the Mira-Titan mass function, against CCL | `pyccl` and `miratitanhmfemulator` |
| [Observables 12 · Lagrangian perturbation theory](jaxccl/12_lagrangian_pt.ipynb) | galaxy spectra at one loop in Lagrangian PT, against velocileptors and CCL | `pyccl` and `velocileptors` |
| [Observables 13 · Baccoemu and the Dark Emulator](jaxccl/13_baccoemu_dark_emulator.ipynb) | Baccoemu's spectra and hybrid bias, and the Dark Emulator's mass function, against CCL | `pyccl`, `baccoemu` and `dark-emulator` |
| [Inference 01 · Derivatives](inference/01_derivatives.ipynb) | exact derivatives of $P(k)$ and the shear $C_\ell$ with respect to all 8 parameters, against finite differences of CLASS and CLASS + CCL | `classy` and `pyccl` (about 1.5 minutes) |
| [Inference 02 · Fisher forecast](inference/02_fisher_forecast.ipynb) | a 3×2pt Fisher forecast with nonlinear bias, TATT alignments and exact low multipoles, and what a simpler model would get wrong | nothing more (under a minute) |

CCL's own example notebooks, from its [CCLX repository](https://github.com/LSSTDESC/CCLX), run on boltzemu with only
their imports changed, each step followed by the same calls with CCL and each figure drawing both codes' results
(`cclx/`): distances, matter power spectra, angular spectra and correlations, generalized tracers, mass functions,
halo profiles, halo-model spectra, the halo model of alignments, perturbation theory, baryonic effects, the
calculator mode, angular spectra beyond Limber and modified gravity. They need `pyccl` and `classy`.

Two pages gather the checks: [against CLASS](checks/01_against_class.ipynb), the emulators' accuracy and speed,
and [against CCL](checks/02_against_ccl.ipynb), every function's accuracy, CCL's own tests and benchmarks run on
boltzemu, and the speed of both codes. They need `classy` and `pyccl`.

`emulation/train_your_own.py` does what `emulation/03` does from the command line (`--help` lists the options;
`--priors` takes a TOML file with your box).
