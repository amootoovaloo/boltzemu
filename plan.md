# boltzemu: neural emulation of the matter power spectrum and its observables, with physics-informed growth networks

*Research plan, 17 December 2026. Status: background, four growth networks and four CLASS emulators
(ΛCDM, $+\sum m_\nu$, $+w_0$, $+w_0 + w_a$), for cold dark matter and baryons and for all matter, at
$0 \le z \le 10$, complete and tested; on top of them, distances, nonlinear $P(k)$, Limber angular
spectra, correlation functions and Gaussian covariances (Section 3.4), all differentiable; next, an
MCMC demonstration (Section 7).*

## Abstract

Bayesian inference in cosmology evaluates the linear matter power spectrum $P(k, z)$ at every step
of a Markov chain Monte Carlo (MCMC) sampler, typically $10^5$–$10^6$ times per analysis. An
Einstein–Boltzmann solver such as CLASS takes about one second per evaluation, which makes it the
dominant cost. boltzemu replaces it with neural networks, written in JAX so that $P(k, z)$ is
compiled and differentiable. The growth factor comes from physics-informed networks, trained on the
growth equation alone (no solver runs), following the trial-solution approach of Lagaris et al.
(1998). The transfer function comes from emulators of CLASS: a network predicts the principal
components of the correction to Eisenstein–Hu over a joint (species, $z$, $k$) table. $n_s$ and
$\sigma_8$ enter analytically. Each model, from ΛCDM to massive neutrinos with $w_0$ and $w_a$, has its
own growth network and emulator, chosen from the cosmology. For ΛCDM, the emulated transfer function agrees with
CLASS to 0.009% up to $z = 10$, and $P(k, z)$ takes 0.6 ms, about 700 times faster than CLASS; with
massive neutrinos, $w_0$ and $w_a$ (six inputs), $P(k, z)$ agrees to about 0.06% for a typical
cosmology and takes 1 ms, about 1200 times faster. On this spectrum boltzemu builds what CCL is used
for: distances, halofit, angular power spectra of cosmic shear and galaxy clustering, correlation
functions and Gaussian covariances, all in JAX, so that a 3×2pt data vector and its derivatives come
from one compiled, differentiable function. A physics-informed transfer function was also explored:
it reached about 1.5% on large scales but did not follow the acoustic oscillations (Section 5.6).

## 1. Motivation

Data-driven emulators of $P(k)$ are well established, using neural networks (CosmoPower, CONNECT),
Gaussian processes or polynomial chaos expansions (emuPK, EuclidEmulator, BACCO). They evaluate in
milliseconds but need $10^3$–$10^5$ solver runs for training. Physics-informed networks replace the
training set by collocation points of the governing equations. boltzemu uses each where it works:
equations for the growth factor, solver runs for the transfer function, and analytic dependence
wherever the physics allows, so that the emulated part stays small, smooth and low-dimensional.

## 2. The linear matter power spectrum

In a flat universe and in linear theory, with $c = 1$ ($H_0 = h/2997.9$ Mpc⁻¹),

$$P(k, z) = \frac{8\pi^2}{25}\,\frac{A_s}{\Omega_{cb}^2 H_0^4}\left(\frac{k}{k_*}\right)^{n_s - 1} k\; T^2(k, z)\; D^2(z), \qquad k_* = 0.05\ \text{Mpc}^{-1}. \tag{1}$$

$D$ is the growth factor of cold dark matter and baryons. $T$ belongs to the chosen spectrum: cold
dark matter and baryons ($P_{cb}$, normalised by $\sigma_{8,cb}$; what galaxy clustering uses) or all
matter ($P_m$, with the massive neutrinos; what lensing sees). Both tend to 1 at small $k$; without
massive neutrinos they are the same. $T$ depends on $z$ near the horizon, where CLASS's growth depends
on scale, and, for $P_m$, wherever the neutrinos do not cluster; both effects are part of the
emulator (Section 3.3).

**Background.** For $n_\nu$ degenerate massive neutrinos and CPL dark energy,

$$E^2(a) = \frac{H^2}{H_0^2} = \Omega_{cb}\,a^{-3} + \Omega_r\,a^{-4} + \Omega_\nu(a) + \Omega_{de}(a), \qquad w(a) = w_0 + w_a(1 - a). \tag{2}$$

$\Omega_r$ holds photons and the massless neutrinos; $\Omega_\nu(a)$ is the full Fermi–Dirac integral
(Gauss–Laguerre quadrature, 80 nodes) at temperature $(4/11)^{1/3}(N_\mathrm{eff}/3)^{1/4}T_\mathrm{CMB}$,
so that massive and massless species together give $N_\mathrm{eff} = 3.044$; $\Omega_{de}$ follows
from flatness. The photon density and the neutrino-to-photon ratio are computed from
$T_\mathrm{CMB} = 2.7255$ K and CODATA constants.

**Growth factor.** In $x = \ln a$, with primes $d/dx$,

$$D'' + \left(2 + \frac{d\ln H}{d\ln a}\right) D' - \frac{3}{2}\,\Omega_{cb}(a)\,D = 0, \qquad D \to a + \tfrac{2}{3}a_\mathrm{eq}\ \text{early}, \tag{3}$$

with $a_\mathrm{eq}$ the ratio of relativistic to clustering matter: the growing mode of the
matter–radiation era (Mészáros). Only cold dark matter and baryons cluster, so with massive
neutrinos (3) is the growth well below the free-streaming scale. The reference solution is RK4 in
$\ln a$ from $a = 10^{-6}$ (4000 steps, cubic Hermite interpolation; the `"ode"` backend).

**Normalisation.** Given $\sigma_8$ (of the chosen spectrum), the spectrum computed with an arbitrary
$A_s$ is rescaled by $(\sigma_8/\sigma_8^{A_s})^2$, with

$$\sigma_8^2 = \int_0^\infty \frac{k^2\, dk}{2\pi^2}\, P(k, 0)\, W^2(kR), \qquad W(x) = \frac{3(\sin x - x\cos x)}{x^3}, \quad R = 8\,h^{-1}\,\text{Mpc}. \tag{4}$$

## 3. Method

### 3.1 Models, inputs and priors

$n_s$ and $\sigma_8$ (or $A_s$) enter equation (1) only as a tilt and an amplitude, so they are never
network inputs. The remaining parameters and their prior box are defined once, in `emulator/core/priors.py`
(Table 1). There are four models, each with its own growth network and emulator; `emulator/core/models.py` chooses
the model from the cosmology. Each network's training range is derived from the box with a margin; a
stored network records its range, refuses to load if the priors no longer fit inside it, and
rejects parameters (and redshifts beyond its grid) outside it, so an MCMC prior cannot silently extend beyond
what a network has seen. The refusal holds inside `jit`, `vmap` and `grad` (`eqx.error_if`, in
`core/models.guard_box`); a handle loaded with `outside_box="nan"` returns NaN at the offending points instead.

*Table 1. Prior box and network inputs.*

| Parameter | Prior | `lcdm` | `nu` | `nu_w` | `nu_w0wa` |
|---|---|---|---|---|---|
| $\omega_{cdm}$, $\omega_b$ | [0.10, 0.14], [0.020, 0.025] | ✓ | ✓ | ✓ | ✓ |
| $h$ | [0.6, 0.8] | ✓ | ✓ | ✓ | ✓ |
| $\sum m_\nu$ (3 degenerate species) | [0.06, 0.5] eV | | ✓ | ✓ | ✓ |
| $w_0$ | [−1.3, −0.7] | | | ✓ | ✓ |
| $w_a$ | [−1.5, 0.3] | | | | ✓ |
| $n_s$, $\sigma_8$ | [0.9, 1.0], [0.6, 1.0] | analytic | analytic | analytic | analytic |

Training ranges: the prior widened by 10% of its width on each side; for the growth networks, which
see $\omega_{cdm}$ and $\omega_b$ only through $\Omega_{cb} = (\omega_{cdm} + \omega_b)/h^2$,
$\Omega_{cb} \in [0.15, 0.5]$. The upper bound on $w_a$ keeps $w_0 + w_a < 0$ over the whole training
box, so that dark energy never behaves like matter at early times.

### 3.2 Growth networks (physics-informed)

Write $D = u\,g$ with $u = a + \tfrac{2}{3}a_\mathrm{eq}$, so that $g = 1$ early on; on
$s = (x - x_i)/(-x_i)$, from 0 at $a_i$ to 1 today, the trial solution

$$g_t(s, \boldsymbol{\mu}) = 1 + s^2 N(s, \boldsymbol{\mu})$$

meets $g = 1$ and $g' = 0$ at the start for any network $N$ (Lagaris et al. 1998), and equation (3)
becomes $g'' + (2a/u + 2 + \epsilon)\,g' + ((3 + \epsilon)\,a/u - \tfrac{3}{2}\Omega_{cb}(a))\,g = 0$,
$\epsilon = d\ln H/d\ln a$. Before $a_i$, $g = 1$. The inputs $\boldsymbol{\mu}$ are those of Table 1
($\Omega_{cb}$ in place of $\omega_{cdm}$, $\omega_b$), scaled to $[-1, 1]$; $\sum m_\nu$ enters as
$\ln\sum m_\nu$, since the neutrinos turn non-relativistic at $a \propto 1/m_\nu$, a moment that then
moves linearly in $s$. Training minimises the squared residual with L-BFGS at scrambled Sobol
collocation points in $(s, \boldsymbol{\mu})$, denser in $s$ near both ends; the coefficients of the
equation depend only on the points and are computed once. Validation is the residual at 4096 other
points. The growth rate $f = d\ln D/d\ln a$ follows by automatic differentiation. Backend
`growth="pinn"`.

*Table 2. The growth networks (`config.GROWTH_DEFAULTS`).*

| Model | $a_i$ | Network | Collocation points | L-BFGS steps |
|---|---|---|---|---|
| `lcdm` | $10^{-3}$ | 2 × 32 | 32 768 | 20 000 |
| `nu`, `nu_w` | $10^{-5}$ (neutrinos still relativistic) | 3 × 64 | 32 768 | 20 000 |
| `nu_w0wa` | $10^{-5}$ | 3 × 64 | 65 536 | 50 000 (20 000, then continued) |

### 3.3 Emulators of CLASS

For each model, CLASS 3.4.5 runs on a scrambled Sobol design over the training box. The target is
the correction to Eisenstein–Hu (1998, same $\omega_{cdm}$, $\omega_b$) and to the growth factor of
equation (3), with the full background of each cosmology:

$$y(k, z) = \ln\frac{T_\mathrm{CLASS}(k, z)}{T_\mathrm{EH}(k)} - \ln\frac{D(z)}{D(0)}, \qquad
T_\mathrm{CLASS}(k, z) = \left[\frac{P_\mathrm{CLASS}(k, z)/k^{n_s}}{P_\mathrm{CLASS}(k_\mathrm{norm}, 0)/k_\mathrm{norm}^{n_s}}\right]^{1/2}, \tag{5}$$

for each spectrum (with massive neutrinos, $P_{cb}$ and $P_m$). $y$ is small and smooth: the residual
of Eisenstein–Hu, the neutrino suppression of small scales, and CLASS's scale-dependent growth near
the horizon. It is tabulated on 51 redshifts ($0 \le z \le 10$) times 1000 log-spaced $k$ ($10^{-5}$
to 50 Mpc⁻¹), for each spectrum. Species and redshift are outputs, not inputs: the table is
flattened, one PCA is fitted over all of it (each component is a whole table; at most 8192 training
cosmologies, through their Gram matrix), and the number of components is the smallest that
compresses the validation set to 0.01% in $T$. A tanh MLP (3 × 128; 3 × 256 for `nu_w0wa`)
maps the scaled inputs to the standardised coefficients. The loss is the mean squared error of the
reconstructed table; since the components are orthonormal, it is computed from the coefficients
alone (scale-weighted), which never needs the training table itself. Training: Adam (cosine decay
from $10^{-3}$, up to 20 000 steps), then full-batch L-BFGS (up to 20 000 steps) from the best Adam
weights. Each stage stops once the largest validation error has not fallen by 1% over 20 checks
(every 100 steps; 50 for `nu_w0wa`), and the weights with the lowest validation error are kept.

Backend `transfer="emulator"`: $T(k, z) = T_\mathrm{EH}(k)\,e^{y(k, z)}$ for the spectrum of
`Cosmology.matter`, interpolated linearly in $\ln k$ and $z$; the growth comes from the `"ode"` or
`"pinn"` backend.

### 3.4 Observables

On top of $P(k, z)$, the modules below follow CCL's conventions and are checked against CLASS, CCL
(given the same spectra) or brute-force calculations (Section 5.5). Each is written so that its
derivatives are exact: fixed-grid quadrature, transforms whose weights do not depend on cosmology,
and one root-finding (the nonlinear scale of halofit) differentiated through the implicit function
theorem.

- **Distances** (`distances`): $\chi(a) = (c/H_0)\int_a^1 da'/(a'^2 E)$ and the age, tabulated in $\ln a$
  and interpolated with cubic Hermite polynomials using the exact derivatives; angular-diameter and
  luminosity distances, distance modulus, volumes, lookback time, the inverse $a(\chi)$.
- **Nonlinear spectrum** (`backends/nonlinear/halofit.py`, `Cosmology`'s `matter_power_spectrum="halofit"`): Takahashi et al. (2012) with the neutrino terms of Bird et al.
  (2012), as in CLASS: $f_\nu$ enters the total-matter spectrum only, and $\Omega_m(z)$ counts the
  matter-like part $\rho - 3p$ of the neutrinos. The nonlinear scale, $\sigma(R) = 1$, is found by
  bisection in $\ln R$ followed by one Newton step, whose derivative is the implicit one.
- **Angular power spectra** (`cells`): Limber integrals over 600 redshifts. Tracers hold arrays only
  ($n(z)$, $b(z)$, $A_\mathrm{IA}(z)$, $s(z)$), so derivatives reach the nuisance parameters too. Cosmic
  shear with NLA intrinsic alignments; galaxy counts with linear bias, magnification and redshift-space
  distortions, the latter by expanding $j_\ell''$ into $j_{\ell-2}$, $j_\ell$, $j_{\ell+2}$, each at its own
  Limber distance (Padmanabhan et al. 2007). Galaxies use $P_{cb}$, lensing $P_m$, and their cross terms
  $\sqrt{P_{cb} P_m}$. CMB lensing (a source plane at $z_* = 1100$) and the integrated Sachs–Wolfe effect:
  the grid continues in $\ln(1 + z)$ past the galaxies, and above $z = 10$, where the emulator ends,
  $P(k, z) = P(k, 10)\,[D(z)/D(10)]^2$. Any $P(k, z)$ can replace halofit (`power=`, CCL's `p_of_k_a`).
  ISW uses the growth rate of all matter (`growth.ode`, `clustering="matter"`): on its very large scales
  the massive neutrinos cluster with the rest.
- **Baryonic feedback** (`baryons`): boosts of the nonlinear spectrum from van Daalen et al. (2019) and
  Schneider & Teyssier (2015), as Equinox modules usable as `power=` and differentiable in their parameters.
- **Halo model** (`jaxccl/halos/`, laid out as CCL's `halos`: massdef, hmfunc, hbias, concentration, profiles,
  calculator, pk): mass definitions ($\Delta$ times the critical or matter density, virial,
  friends-of-friends) and the conversion between them; mass functions of Tinker et al. (2008, 2010),
  Sheth & Tormen (1999), Press & Schechter (1974), Watson et al. (2013), Despali et al. (2016) and Bocquet
  et al. (2016); halo bias of Tinker et al. (2010) and Sheth & Tormen; concentrations of Duffy et al.
  (2008), Klypin et al. (2011), Prada et al. (2012), Bhattacharya et al. (2013), Diemer & Kravtsov (2015)
  and Ishiyama et al. (2021); NFW and Hernquist profiles (analytic transforms), Einasto (FFTLog or
  Gauss–Legendre, checked against brute force); galaxies by a halo occupation distribution (HOD); integrals
  over $\log_{10} M$ with CCL's Simpson rule and low-mass correction; the halo-model $P(k)$, the trispectrum of one
  to four halos, and the super-sample response with the number-counts counterterm (or with linear bias); cluster
  counts for any selection in mass and scale factor; the profiles in real space and projected, and the shear,
  convergence and magnification of one halo, by quadrature along the line of sight (truncated or not, Einasto and
  the pressure included). In the 4-halo term the parts from $F_2$ and $F_3$ cancel for $k_1 \ll k_2$, as
  $(k_2/k_1)^2$: the angular averages of the kernels are taken in closed form. Root-finding (Ishiyama et
  al., the mass conversion) ends with a Newton step, so derivatives are exact. The halos' matter is that of
  `cosmo.matter` (CCL uses all matter).
- **Smaller functions**: densities of each species, the critical surface density, $\sigma_V$, $k_\mathrm{NL}$,
  the radial kernels, and $\xi(r, \mu)$, $\xi(\pi, \sigma)$ of the Kaiser model.
- **Beyond the training set**: curvature (`Omega_k`: the growth, $T \to T (1 - 3K/k^2)$, $r(\chi)$ in distances
  and kernels, $k^2/(k^2 - 3K)$ in the lensing and ISW kernels, halofit with $\Omega_\mathrm{de} = 1 - \Omega_m$ as
  CLASS), the CMB temperature (`T_CMB`: $T(k, z; \omega)$ at the reference temperature for $\omega/t^3$, $k/t$,
  $1 + z' = t(1 + z)$), neutrino hierarchies and one massive species (`mass_split`), and $N_\mathrm{eff}$: corrections
  $\delta y$ to the emulators learnt from pairs of CLASS runs (512 to 2048 pairs each; they do not depend on dark
  energy to 0.001%). All need `growth="ode"`.
- **Covariances** (`covariances`): the Gaussian covariance of binned $C_\ell$ with shape and shot noise,
  so that a Fisher matrix needs only `jax.jacfwd` of the data vector; the connected non-Gaussian and
  super-sample covariances in the Limber approximation, from trispectra tabulated as `Tk3D` (the halo
  model's, interpolated in $\ln T$ on triangles that follow its ridge at $k_1 = k_2$), with $\sigma_B^2$ of a disc whose
  window is precomputed. The redshift grid is log-spaced near $z = 0$, where the 1-halo term of low multipoles comes from.

## 4. Software design

### 4.1 Interface

Following the Core Cosmology Library (CCL), an immutable `Cosmology` holds the parameters, and the
components are chosen by name:

```python
import boltzemu as bp

cosmo = bp.Cosmology(omega_cdm=0.12, omega_b=0.0224, h=0.67, n_s=0.965, sigma8=0.81,
                     m_nu=0.15, n_massive_nu=3, w0=-0.9, wa=-0.5,   # optional; default ΛCDM
                     transfer="emulator",   # or "eisenstein_hu", or an emulator
                     growth="pinn",         # or "ode", or a family of growth networks
                     matter="cb")           # or "total"; sigma8 is that of this spectrum
# mg_parametrization=bp.MuSigmaMG(mu_0=..., sigma_0=...): modified gravity, with growth="ode"

pk = cosmo.linear_power(k, z)      # equation (1), normalised with equation (4); shape (n_z, n_k)
pnl = cosmo.nonlinear_power(k, z)  # halofit
d_l = bp.distances.luminosity_distance(cosmo, a)

shear = bp.WeakLensing(z_n, n_source, ia_amplitude=a_ia)               # arrays on z_n
counts = bp.NumberCounts(z_n, n_lens, bias, magnification=s, rsd=True)
cl = bp.angular_cl_matrix(cosmo, [counts, shear], ell)                 # (2, 2, n_ell)
xi_plus = bp.correlations.angular_correlation(ell, cl[1, 1], theta, "GG+")
```

- **CCL's names and signatures** (`jaxccl/`, also at the top level; `from boltzemu import jaxccl as ccl` reads
  like CCL code): the distance functions,
  `linear_matter_power`, `nonlin_matter_power`, `sigmaR`, `sigma8`, `growth_factor`, `growth_rate`,
  `WeakLensingTracer`, `NumberCountsTracer`, `angular_cl`, `correlation`, `correlation_3d`,
  `correlation_multipole`; `Cosmology` also accepts CCL's `Omega_c` and `Omega_b`. Code written for CCL
  runs with `bp` in place of `ccl` (tested against CCL).
- **Interchangeable backends** with one interface; a backend that does not cover a cosmology
  (e.g. Eisenstein–Hu with massive neutrinos) refuses it with a clear error.
- **One implementation of equations (1) and (4)** in `Cosmology`; backends supply only $T$ and $D$, unless
  `transfer=` is an emulator of the linear $P(k, z)$ itself.
- **Emulators as CCL has them.** `transfer=` (CCL's `transfer_function=`) takes a backend name, a trained
  family of transfer emulators, or an emulator of the linear $P(k, z)$; `matter_power_spectrum=` takes
  `"halofit"` or an emulator of the nonlinear $P(k, z)$; `p_of_k_a=` passes a spectrum per call (CCL's
  `Pk2D` route).
- **Self-describing emulators.** At run time only an emulator's description is read (Section 4.2), never
  the training recipe, so changing `emulator/core/priors.py` affects the next emulator trained only.
- **One model choice** (`emulator/core/models.py`) for boltzemu's emulators and growth networks; inside
  `jit`, an unknown $w_0$ or $w_a$ selects the most general model that may be needed, and a family without
  the exact model uses the most specific more general one it has.
- **Three homes for numbers.** `constants.py`: physical constants and the definitions a trained
  network depends on (recorded in each description as its conventions). `emulator/core/priors.py`: the
  parameter box and the training ranges (the recipe). `emulator/core/config.py`: training settings (CLASS
  grids and set sizes, network sizes, optimisers, early stopping) as frozen pydantic models, overridden by
  a TOML file in `configs/`.

### 4.2 Package layout

```
boltzemu/
├── pyproject.toml          # independent of the channel's project; the boltzemu-emulator command
├── plan.md
├── src/boltzemu/
│   ├── constants.py        # physical constants and definitions the trained networks depend on
│   ├── cosmology.py        # Cosmology: P(k, z), sigma8 normalisation; transfer=, growth=, matter_power_spectrum=
│   ├── background.py       # Expansion: E(a), Omega_cb(a), massive neutrinos, CPL dark energy
│   ├── device.py           # CPU or GPU: set_device, on_device, BOLTZEMU_DEVICE
│   ├── backends/           # how Cosmology computes P(k, z)
│   │   ├── class_runs.py   # CLASS runs: the reference (training data, tests, notebooks), not a backend
│   │   ├── growth/         # D(z): ode.py, pinn.py (GrowthNetworks); exact.py: for tests
│   │   ├── nonlinear/      # the nonlinear P(k, z) of matter_power_spectrum=: halofit.py
│   │   └── transfer/       # T(k, z): eisenstein_hu.py, emulator.py (TransferEmulators)
│   ├── emulator/           # trained networks, each a self-describing folder
│   │   ├── core/           # shared: description.py, registry.py, inputs.py, table.py (PCA + MLP), pca.py,
│   │   │                   #   training.py, networks.py; the recipe: priors.py, models.py, config.py, paths.py
│   │   ├── transfer/       # kind: CLASS's transfer function (data.py: CLASS sets; network.py)
│   │   ├── growth/         # kind: the physics-informed growth networks (network.py)
│   │   ├── power/          # kind: P(k, z) itself, linear or nonlinear, trained from arrays
│   │   ├── sets/default/   # the published networks: transfer/<model>/, growth/<model>/
│   │   ├── api.py          # bp.emulator.load, describe, train; EmulatorSet
│   │   └── cli.py          # boltzemu-emulator: generate, train, describe
│   ├── jaxccl/             # the CCL port, built on Cosmology; __init__.py carries CCL's names (with names.py)
│   │   ├── distances.py    # distances, volumes, times, densities, critical surface density (CCL's background)
│   │   ├── power.py        # P(k) at a, sigma(R), sigma_V, k_NL, sigma8(a), growth factor and rate, f sigma8
│   │   ├── cells.py        # tracers, kernels and Limber angular power spectra
│   │   ├── nonlimber.py    # the same without Limber, for the linear spectrum (FFTLog)
│   │   ├── nl_pt.py        # one-loop perturbation theory: galaxy bias, TATT alignments (EulerianPTCalculator)
│   │   ├── correlations.py # angular, 3D and redshift-space correlation functions
│   │   ├── covariances.py  # Gaussian, connected non-Gaussian and super-sample covariances; Tk3D
│   │   ├── baryons.py      # baryonic feedback: van Daalen et al. (2019), Schneider & Teyssier (2015)
│   │   ├── names.py        # CCL-named wrappers (a scalar a gives arrays shaped like k)
│   │   └── halos/          # the halo model, as ccl.halos: massdef, hmfunc, hbias, concentration, profiles
│   │                       #   (NFW, Hernquist, Einasto, HOD, electron pressure, CIB, satellite shear), calculator, pk,
│   │                       #   pk_4pt (trispectrum of 2 to 4 halos)
│   ├── log.py              # messages: the "boltzemu" logger shown with rich; set_logging, progress
│   └── plotting/           # figure style (boltzemu.mplstyle) and helpers
├── configs/                # TOML files that override emulator/core/config.py for a run
├── scripts/                # benchmark.py (CPU or GPU timings); wrappers of boltzemu-emulator kept for habit
├── data/                   # CLASS sets per model: parameters, grids and y (float32; T rebuilt from y)
├── tests/                  # core at the top (with test_architecture.py); emulator/ and jaxccl/: against
│                           #   the ODE, CLASS, CCL and held-out cosmologies
└── tutorials/            # notebooks (and their figures) for users and for Section 5: emulation/ (01-03),
                            #   jaxccl/ (01-06), inference/ (01 derivatives, 02 Fisher forecast), 00_getting_started,
                            #   emulation/04_train_your_own (+ script); numbered within each folder;
                            #   tutorials/README.md says what each needs
```

**Emulators.** An emulator is one folder: its network, its compression where it has one, and
`description.json`, the contract it carries (`emulator/core/description.py`): a format version, its kind,
its inputs (named as `Cosmology` supplies them, `emulator/core/inputs.py`), the box it was trained on, its
grids, the conventions it depends on (neutrino species and temperature, $N_\mathrm{eff}$, $T_\mathrm{CMB}$,
the normalisation of $T(k)$), its provenance (date, commit, package versions) and its training configuration.
When it is loaded its conventions are checked against `constants.py`. A *kind* is what an emulator predicts
(`transfer`, `growth`, `linear_power`, `nonlinear_power`; later `cmb`) and has its own sub-folder of
`emulator/`; a *family* is a folder of one kind's models; a *set* is a folder of families. Names are looked
up in the package's `sets/`, then in `BOLTZEMU_EMULATORS`; new networks are written to a named set or a path,
never into `sets/default` unless asked (`--overwrite-default`). A new kind needs a sub-folder of `emulator/`
(what it learns, how its data are made, how its output is compressed), its description fields and, if it is
public, a thin module (as `cmb.py` would be).

**Dependencies** (checked by `tests/test_architecture.py`): `jaxccl/` never imports `emulator/`, and
`cosmology.py` and `backends/` never import `jaxccl/` (it sits on top of them);
`emulator/core/` imports no kind; a kind imports no other kind; `backends/` use a kind only through its
`network.py`.

### 4.3 Framework

JAX in double precision, Equinox for the networks, Optax for Adam and L-BFGS. `Cosmology` is an
Equinox module, so `jit`, `vmap` and `grad` apply to its parameters: batched evaluation over
cosmologies, exact derivatives for the equation residuals, and gradients of $P(k, z)$ for
gradient-based samplers (HMC, NUTS) through NumPyro or BlackJAX.

CPU or GPU: `bp.set_device("cpu" | "gpu" | "auto")` sets JAX's default device (also after JAX has
started), `bp.on_device` does so for one block, and `BOLTZEMU_DEVICE` without code; the weights are not
tied to a device. The `gpu` extra installs JAX for CUDA 12. Batching over cosmologies is `jax.vmap` over
the parameters; without massive neutrinos a traced $w_0$, $w_a$ selects `lcdm`, checked at run time
(`models.check_lambda`). Double precision is kept: fast on data-centre GPUs (A100, H100), slow on consumer
ones; whether float32 keeps the accuracy is open (Section 8). Not yet run on a GPU: `scripts/benchmark.py`.

## 5. Results

Fiducial cosmology: $\omega_{cdm} = 0.12$, $\omega_b = 0.0224$, $h = 0.67$, $n_s = 0.965$; CLASS 3.4.5.
Errors are relative and given in per cent; $P(k, z)$ is compared at the same $\sigma_8$ over
$10^{-4} \le k \le 1$ Mpc⁻¹.
For reference, Eisenstein–Hu with the exact growth is within 3.8% of CLASS (rms 1.5%).

### 5.1 Background and growth equation

*Table 3. Equations (2) and (3) against CLASS.*

| Case | $E(a)$, $0 \le z \le 10^4$ | $D(z)/D(0)$, $0.5 \le z \le 5$ |
|---|---|---|
| ΛCDM | 0.00006% | 0.0001% |
| $\sum m_\nu = 0.06$ eV, one massive species | 0.00004% | 0.0001% |
| $\sum m_\nu = 0.3$ eV, three massive species | 0.000008% | 0.0001% |
| $w_0 = -0.9$, $w_a = 0.1$ | 0.00006% | 0.0001% |
| $\sum m_\nu = 0.1$ eV, $w_0 = -0.95$, $w_a = -0.2$ | 0.00004% | < 0.001% |

Radiation matters: without it, $D(z)/D(0)$ differs from CLASS by 0.08% at $z = 5$.

### 5.2 Growth networks

Notebook `tutorials/emulation/01_growth.ipynb` checks the published networks (trained with
`boltzemu-emulator growth train`; 7 minutes for `lcdm`).

*Table 4. The growth networks against the integration of equation (3).*

| Test | `lcdm` | `nu` | `nu_w` | `nu_w0wa` |
|---|---|---|---|---|
| $D(a)$ over the training box, max | 0.0074% | 0.041% | 0.053% | 0.15% |
| Same, rms | 0.001% | 0.007% | 0.01% | 0.016% |
| $D(z)/D(0)$, fiducial, $0 \le z \le 5$ | 0.001% | 0.001% | 0.006% | 0.004% |
| $f(z)$, by automatic differentiation | 0.003% | 0.002% | 0.006% | 0.006% |
| Training (for all but `lcdm`, alongside the CLASS runs) | 7 min | 55 min | 56 min | 3.7 h |

Fiducial: $\sum m_\nu = 0.15$ eV, $w_0 = -0.9$, $w_a = -0.5$, as far as each model goes; $D(a)$ is checked
for $a \ge a_i$ ($10^{-3}$ for ΛCDM, $10^{-5}$ otherwise) at 200 random points of the box (ΛCDM: a
$241 \times 71 \times 25$ grid). For ΛCDM, $P(k, z)$ with the network agrees with the integration to
0.002%; $\partial D(a = 1)/\partial\Omega_{cb}$ by automatic differentiation is 0.60112, against 0.60124
by finite difference of the integration; $D$ at 100 redshifts takes 41 µs (integration: 620 µs). Two
choices mattered for the neutrino models: $\ln \sum m_\nu$ as input (the largest error of `nu` fell
from 0.11% to 0.041%, with a 3 × 64 network and 20 000 steps), and longer
training for `nu_w0wa` (0.28% $\to$ 0.15%).

### 5.3 ΛCDM emulator

Notebook `tutorials/emulation/02_emulator.ipynb`; 1024 / 256 / 256 training / validation / test cosmologies.

*Table 5. The `lcdm` emulator against CLASS.*

| Test | Result |
|---|---|
| PCA over the $(z, k)$ table | 10 components (validation compression error 0.0097%) |
| $T(k, z)$, 256 held-out cosmologies, all $k$, $0 \le z \le 10$ | max 0.009%, rms 0.0005%; the same at every redshift |
| Same, the 147 inside the prior | max 0.007% |
| $P(k, z)$, emulator + growth network, fiducial, $z = 0$–4 | max 0.007–0.009% |
| Time for $P(k)$ at 1000 $k$, compiled | 0.63 ms (CLASS: 0.43 s per run, 680 times slower) |
| $\partial P(k = 0.1)/\partial\omega_{cdm}$ at fixed $\sigma_8$: autodiff vs finite difference of CLASS | 10349 vs 10392 Mpc³ (0.4%) |

Emulating redshift as part of the output table matters: a first emulator at $z = 0$ only, combined
with a scale-independent $D(z)$, was off by up to 0.56% at $k = 10^{-4}$ Mpc⁻¹ and $z = 4$, where
CLASS's growth depends on scale. The joint $(z, k)$ PCA removed this error without adding an input,
and extending the table from $z = 5$ to 10 added no components.

### 5.4 Emulators with massive neutrinos and dark energy

Notebook `tutorials/emulation/03_emulator_extensions.ipynb`. CLASS on 24 cores: 4096 / 512 / 512 cosmologies
for `nu` (22 min), 8192 / 1024 / 1024 for `nu_w` (53 min), 16 384 / 2048 / 2048 for `nu_w0wa`
(109 min), each run giving both spectra.

*Table 6. The extended emulators against CLASS.*

| Test | `nu` | `nu_w` | `nu_w0wa` |
|---|---|---|---|
| Principal components | 21 | 39 | 50 |
| $T(k, z)$, held-out cosmologies, all $k$, $0 \le z \le 10$, $P_{cb}$ / $P_m$: max | 512: 0.047% / 0.052% | 1024: 0.064% / 0.066% | 2048: 0.36% / 0.36% |
| Same, rms | 0.002% / 0.003% | 0.003% / 0.003% | 0.007% / 0.008% |
| Same, inside the prior: max | 252: 0.021% | 419: 0.029% | 690: 0.12% |
| Errors below 0.02% | 99.9% | 99.8–99.9% | 97.7–97.9% |
| $P_{cb}(k, z)$ vs CLASS, fiducial, $z = 0$–10: max | 0.017% | 0.032% | 0.060% ($P_m$: 0.057%) |
| Time for $P(k)$ at 1000 $k$, compiled, with the growth network | | | 1.0 ms (CLASS: 1.2 s, 1200 times slower) |

Fiducial: $\sum m_\nu = 0.15$ eV, $w_0 = -0.9$ (`nu_w`, `nu_w0wa`), $w_a = -0.5$ (`nu_w0wa`).

Each added input roughly doubles the number of components and the error. `nu` and `nu_w` are about
as accurate as before the extension to both spectra and $z \le 10$ (validation errors 0.049% and
0.069%, against 0.050% and 0.11% before), helped by longer L-BFGS
training and an early-stopping rule that counts slow but steady progress. For `nu_w0wa` the eight
largest validation errors (0.21–0.26%) all sit where $-0.33 \le w_0 + w_a \le -0.22$, outside the
prior, at $z \approx 0$ and $10^{-4} \lesssim k \lesssim 10^{-2}$ Mpc⁻¹: there dark energy is not
negligible at early times, and its perturbations (CLASS's PPF treatment) likely matter on the
largest scales. A wider network (3 × 256) did not change this
corner, so more CLASS runs there are the likely remedy.

### 5.5 Observables

Notebook `tutorials/jaxccl/01_observables.ipynb` (the Fisher forecast: `tutorials/inference/02_fisher_forecast.ipynb`), for $\sum m_\nu = 0.15$ eV, $w_0 = -0.9$, $w_a = -0.5$.

*Table 7. The observables against CLASS, CCL (given the same spectra) and brute-force references.*

| Quantity | Reference | Largest error |
|---|---|---|
| Angular-diameter and luminosity distances, $0.01 \le z \le 1000$ | CLASS | 0.00016% |
| Age | CLASS | 0.0001% |
| Halofit, formula alone (CLASS's linear $P$ as input) | CLASS | 0.001% (ΛCDM, $\nu$), 0.007% ($w_0 w_a$) |
| Halofit on the emulator, $10^{-3} \le k \le 30$ Mpc⁻¹, $0 \le z \le 4$ | CLASS | 0.05% |
| $C_\ell$: shear with IA, galaxy–galaxy lensing, clustering with magnification, $10 \le \ell \le 3000$ | CCL | 0.065% |
| $C_\ell$ of clustering with RSD (Limber) | exact non-Limber $C_\ell$ (CCL, FKEM) | 1.3% at $\ell = 10$, 0.2% at $\ell = 20$ (CCL's Limber: 11%, 3%) |
| $w(\theta)$, $\gamma_t(\theta)$, $\xi_\pm(\theta)$, 1′ to 5° | integer-$\ell$ sum with a cubic spline | 0.03% of the largest value |
| $\xi_{0,2,4}(r)$, $1 \le r \le 200$ Mpc | brute-force integral | 0.007% of the largest value |
| Trispectrum of 2, 3 and 4 halos, matter and galaxies, $10^{-3} \le k \le 5$ Mpc⁻¹, smooth $P(k)$ | brute force from the wavevectors | 0.002% |
| Connected covariance of cosmic shear, default table, $20 \le \ell \le 3000$ | projection without a table | 0.2% on the diagonal (CCL: 4.6%), 0.8% elsewhere |
| Cluster counts, $M > 10^{14}$ to $10^{14.6}\,M_\odot$, $0.1 < z < 1.5$ | CCL | 0.024% |
| Shear, convergence and magnification of one halo (NFW, Hernquist) | CCL | 0.03% |
| Curvature, $|\Omega_k| \le 0.05$, $k > 10^{-3}$ Mpc⁻¹ (the effect on $P$) | CLASS | 0.08% |
| $T_\mathrm{CMB}$, 2.65 to 2.8 K (rescaling) | CLASS | 0.034% |
| $N_\mathrm{eff}$, 2.3 to 4.6 | CLASS | 0.1% (corrections: 0.16% on their test sets) |
| Neutrino hierarchies, one massive species (the effect on $P$) | CLASS | 0.006% |
| Distances with curvature, $N_\mathrm{eff}$, $T_\mathrm{CMB}$, hierarchies | CLASS | 0.0003% |
| Derivatives of a 3×2pt data vector (5 parameters, under `jit`) | finite differences | 0.000002% |

Against the brute-force references, boltzemu's angular correlation functions are more accurate than
CCL's Bessel method (up to 3.5% off at 5°), and its three-dimensional ones as accurate as CCL's FFTLog.
A 3×2pt data vector of seven tracers (three lens bins with RSD and magnification, four source bins with
intrinsic alignments; 560 numbers) takes 0.13 s once compiled, and its Jacobian with respect to nine
parameters about 7 s including compilation. The Fisher forecast of `inference/02` adds nonlinear galaxy bias, TATT
alignments and exact low multipoles (14 parameters), and keeps galaxies to $k < 0.3$ Mpc⁻¹: for 5000 deg²,
$\sigma(w_0) = 0.25$ and $\sigma(w_a) = 1.1$. With linear bias and alignments on the same scales, the errors look the same but
$w_0$ is off by about $6\sigma$ (first-order estimate), nearly all of it from the galaxy bias.

### 5.6 Physics-informed transfer function (set aside)

Explored and abandoned; its code has since been removed, and only the findings are recorded here. The simplified perturbation equations (Newtonian gauge; cold dark
matter, baryons, photons and massless neutrinos to $\ell = 6$; tight coupling; tanh recombination),
solved with stiff ODE solvers, reproduce CLASS's $P(k, 0)$ to 3.2% (Eisenstein–Hu: 3.8%) at about
70 s per cosmology. Networks trained on these equations alone, with time-marching over up to 38
windows, scaled variables, the total photon–baryon momentum in place of the stiff photon velocity
equation, and the radiation-streaming approximation after decoupling, reproduce $T(k)$ to about 1.5%
for $k \lesssim 0.035$ Mpc⁻¹, but not the fast, damped acoustic oscillations before recombination
(median error about 24% at those scales in the last design): the combination of stiffness,
oscillations and long integration times is the known failure mode of physics-informed networks. This
remains an open problem.

## 6. Limitations

- Three degenerate massive neutrinos only (no single massive species); dark energy other than a
  cosmological constant only together with massive neutrinos ($\sum m_\nu \ge 0.06$ eV, the physical
  minimum, is always present in the extended models).
- $z \le 10$; no CMB lensing yet.
- The angular power spectra use the Limber approximation (for clustering, 3% off at $\ell = 10$ and
  0.1% at $\ell = 100$, against the exact result); galaxy bias is linear, intrinsic alignments follow
  the NLA model, and the covariance is Gaussian only.
- The nonlinear spectrum is halofit, itself accurate to a few percent against simulations on small
  scales; there are no baryonic feedback models.
- Accuracy is set by the number of CLASS runs and training steps, which grow with the number of
  inputs: inside the prior, the six-input emulator is about 17 times less accurate than ΛCDM (0.12%
  against 0.007% at worst), and the six-input growth network about 20 times; the emulator is weakest
  where $w_0 + w_a$ approaches zero.

## 7. Work plan

Done: background with massive neutrinos and CPL dark energy; growth networks and emulators for four
models, both spectra, $0 \le z \le 10$; distances, halofit, Limber $C_\ell$, correlation functions and
Gaussian covariances; tests and notebooks (`jaxccl/02`: the later features against CCL); package split into `backends/`, `jaxccl/` (the CCL port) and `emulator/` (self-describing networks, sets, P(k) emulators);
CCL's names and signatures at the top level; CPU or GPU (`set_device`); user-supplied $P(k, z)$, baryonic
feedback, CMB lensing and ISW, the halo model with galaxies (HOD) and the non-Gaussian covariances, and
CCL's smaller functions (Section 3.4). Next:

1. More of CCL (Section 8), starting with what reuses existing pieces.
2. A first run of `scripts/benchmark.py` on a GPU.
3. Optionally, more CLASS runs for `nu_w0wa` near $w_0 + w_a \to 0$.
4. Dissemination: Episode 03 of *AI for Science*, and possibly a journal article.

Deferred (17 December 2026): the MCMC demonstration of a 3×2pt analysis with a gradient-based sampler.

## 8. Open questions

- Float32 on GPUs: do the networks and observables keep their accuracy (consumer GPUs, Apple)?
- Is the primary output a channel episode or an article? This sets the target accuracy.
- A single massive species (Planck's baseline) as an alternative to three degenerate ones.
- CAMB as a second reference.
- Not planned from CCL: features that call external codes there (the mass functions of Bocquet et al. 2020 and
  Nishimichi et al. 2019, Lagrangian perturbation theory, BACCO).

## References

*Bibliographic details to be verified before any publication.*

- Blas, D., Lesgourgues, J. & Tram, T. (2011). The Cosmic Linear Anisotropy Solving System (CLASS) II: approximation schemes. *JCAP* 07, 034.
- Bird, S., Viel, M. & Haehnelt, M. G. (2012). Massive neutrinos and the non-linear matter power spectrum. *MNRAS* 420, 2551.
- Chevallier, M. & Polarski, D. (2001). Accelerating universes with scaling dark matter. *Int. J. Mod. Phys. D* 10, 213.
- Chisari, N. E. et al. (2019). Core Cosmology Library: precision cosmological predictions for LSST. *ApJS* 242, 2.
- Dodelson, S. & Schmidt, F. (2020). *Modern Cosmology*, 2nd ed. Academic Press.
- Eisenstein, D. J. & Hu, W. (1998). Baryonic features in the matter transfer function. *ApJ* 496, 605.
- Hamilton, A. J. S. (2000). Uncorrelated modes of the non-linear power spectrum. *MNRAS* 312, 257.
- Hu, W. & Sugiyama, N. (1996). Small-scale cosmological perturbations: an analytic approach. *ApJ* 471, 542.
- Krishnapriyan, A. S., Gholami, A., Zhe, S., Kirby, R. M. & Mahoney, M. W. (2021). Characterizing possible failure modes in physics-informed neural networks. *NeurIPS* 34.
- Lagaris, I. E., Likas, A. & Fotiadis, D. I. (1998). Artificial neural networks for solving ordinary and partial differential equations. *IEEE Trans. Neural Networks* 9(5), 987.
- Lesgourgues, J. (2011). The Cosmic Linear Anisotropy Solving System (CLASS) I: overview. arXiv:1104.2932.
- Lewis, A., Challinor, A. & Lasenby, A. (2000). Efficient computation of CMB anisotropies in closed FRW models. *ApJ* 538, 473.
- Linder, E. V. (2003). Exploring the expansion history of the universe. *Phys. Rev. Lett.* 90, 091301.
- Ma, C.-P. & Bertschinger, E. (1995). Cosmological perturbation theory in the synchronous and conformal Newtonian gauges. *ApJ* 455, 7.
- Padmanabhan, N. et al. (2007). The clustering of luminous red galaxies in the Sloan Digital Sky Survey imaging data. *MNRAS* 378, 852.
- Raissi, M., Perdikaris, P. & Karniadakis, G. E. (2019). Physics-informed neural networks. *J. Comput. Phys.* 378, 686.
- Spurio Mancini, A. et al. (2022). CosmoPower: emulating cosmological power spectra for accelerated Bayesian inference. *MNRAS* 511, 1771.
- Takahashi, R., Sato, M., Nishimichi, T., Taruya, A. & Oguri, M. (2012). Revising the halofit model for the nonlinear matter power spectrum. *ApJ* 761, 152.
- Wight, C. L. & Zhao, J. (2020). Solving Allen–Cahn and Cahn–Hilliard equations using the adaptive physics informed neural networks. arXiv:2007.04542.
- Emulators to cite: emuPK, EuclidEmulator, BACCO, CONNECT (details to add).

---

*Note.* For the commercial perspective on repeated-solve applications, see
[../A2Zacademy/Founder/plan.md](../A2Zacademy/Founder/plan.md).
