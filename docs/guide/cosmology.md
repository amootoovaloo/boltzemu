# The cosmology

`bp.Cosmology` holds the parameters and chooses how $P(k, z)$ is computed. It is immutable (an Equinox module), so
it can be passed through `jit`, `vmap` and `grad`.

$$
P(k, z) = \frac{8 \pi^2}{25} \frac{A_s}{\Omega_m^2 H_0^4} \left(\frac{k}{k_\mathrm{pivot}}\right)^{n_s - 1}
k\, T^2(k, z)\, D^2(z)
$$

with $T$ from the transfer backend and $D$ from the growth backend. Give either `sigma8` or `A_s`.

## Parameters

| Parameter | Meaning | Default |
|---|---|---|
| `omega_cdm`, `omega_b` | physical densities $\Omega h^2$ (or CCL's `Omega_c`, `Omega_b`) | required |
| `h`, `n_s` | Hubble parameter, spectral index | required |
| `sigma8` or `A_s` | amplitude | one of the two |
| `m_nu` | sum of the neutrino masses, eV, or a list of masses (as in CCL) | 0 |
| `mass_split` | `"normal"`, `"inverted"` (three masses with the measured splittings), `"equal"` (three equal masses), `"single"` (one massive species), `"list"` (`m_nu=[m1, m2, m3]`): CCL's values and meanings | `"normal"`, as in CCL |
| `w0`, `wa` | dark energy, $w(a) = w_0 + w_a (1 - a)$ | $-1$, 0 |
| `Omega_k` | curvature, positive for an open universe | 0 |
| `Neff` | effective number of neutrino species, the massive ones included | 3.044 |
| `T_CMB` | CMB temperature today, K | 2.7255 |
| `matter` | `"cb"` (cold dark matter and baryons) or `"total"` (with the massive neutrinos) | `"cb"` |
| `mg_parametrization` | $\mu$–$\Sigma$ modified gravity, `bp.MuSigmaMG(mu_0, sigma_0)` | none |

## Backends

| | Name | Covers |
|---|---|---|
| Transfer function | `"emulator"` | the shipped emulators of CLASS: everything above |
| | `"eisenstein_hu"` | ΛCDM with massless neutrinos (any curvature, any $T_\mathrm{CMB}$) |
| | `bp.emulator.load(...)` | another trained family, or an emulator of $P(k, z)$ itself |
| | a function `(k, a, cosmo) -> T` | your own, called as CCL's spectra are |
| Growth factor | always | the growth equation with the full background: everything above |
| Nonlinear $P(k)$ | `"halofit"` | Takahashi et al. (2012) on the linear spectrum, as CCL has it: Bird et al.'s neutrino terms, $w = w_0$ at every redshift |
| | an emulator, or `(k, a, cosmo) -> P` | your own, a `Pk2D` included, as in CCL |

## How the extensions are computed

- **Curvature.** On scales well inside the curvature radius the transfer function is that of the flat universe:
  curvature changes the growth, which the growth equation computes, and the Poisson equation, $(k^2 - 3K)\Phi$,
  which multiplies $T$ by $1 - 3K/k^2$. Distances use $r(\chi) = \sin(\sqrt{K}\chi)/\sqrt{K}$; angular spectra use
  it in the Limber wavenumber and the lensing kernels, and the Poisson factor in the lensing and ISW kernels.
  Halofit takes $\Omega_\mathrm{de} = 1 - \Omega_m$, as CLASS does. Against CLASS: 0.03% for
  $|\Omega_k| \le 0.05$ and $k > 10^{-3}$ Mpc⁻¹. Angular spectra without the Limber approximation need a flat
  universe.
- **$T_\mathrm{CMB}$.** Early-universe physics depends on the densities at a given temperature, so $T(k, z)$ at
  $T_\mathrm{CMB} = t \times 2.7255$ K equals that at the reference temperature for $\omega/t^3$, $k/t$ and
  $1 + z' = t(1 + z)$. Exact to 0.02% against CLASS, with no training.
- **Hierarchies, one massive species, any list of masses, $N_\mathrm{eff}$.** Small corrections to the emulators'
  $\ln T$, learnt from pairs of CLASS runs (`boltzemu.emulator.transfer.corrections`; how, in the
  [neutrino tutorial](../tutorials/emulation/05_neutrino_masses.ipynb)); they hardly depend on dark energy, so one
  correction serves every model.
- **The growth factor with massive neutrinos.** `growth_factor`, `growth_factor_unnorm` and `growth_rate` are CCL's:
  the massive neutrinos cluster with the rest of the matter, $\tfrac{3}{2}\Omega_\mathrm{m}(a)$ in the growth
  equation, as on scales above their free-streaming length; the tracers (intrinsic alignments, redshift-space
  distortions) use it too, as CCL's do. `clustering="cb"` gives the growth of cold dark matter and baryons alone,
  $\tfrac{3}{2}\Omega_\mathrm{cb}(a)$, the growth on smaller scales and the one $P(k)$ uses: 1% apart at $a = 0.1$
  for $\sum m_\nu = 0.1$ eV.
- **The $A_s$ normalisation.** $A_s$ is defined outside the horizon, where the perturbations of the radiation,
  and of the massive neutrinos at their adiabatic sound speed, source the growth too: the amplitude today is that of
  this mode, and the time dependence that of the growth backend. Against CLASS, 0.01% in ΛCDM and 0.02% with massive
  neutrinos. With $w \neq -1$ CLASS's perturbations of the dark-energy fluid change the amplitude outside the
  horizon by a few tenths of a percent (0.7% for $w_0 = -0.9$): there, normalise with `sigma8`.
