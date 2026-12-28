# The cosmology

`bp.Cosmology` holds the parameters and chooses how $P(k, z)$ is computed. It is immutable (an Equinox module), so
it can be passed through `jit`, `vmap` and `grad`.

$$
P(k, z) = \frac{8 \pi^2}{25} \frac{A_s}{\Omega_m^2 H_0^4} \left(\frac{k}{k_\mathrm{pivot}}\right)^{n_s - 1}
k\, T^2(k, z)\, D^2(z)
$$

with $T$ from the transfer backend and $D$ CCL's growth factor (the only one boltzemu has; with massive neutrinos
the dependence on scale lives in $T(k, z)$). Give either `sigma8` or `A_s`.

## Parameters

| Parameter | Meaning | Default |
|---|---|---|
| `omega_cdm`, `omega_b` | physical densities $\Omega h^2$ (or CCL's `Omega_c`, `Omega_b`) | required |
| `h`, `n_s` | Hubble parameter, spectral index | required |
| `sigma8` or `A_s` | amplitude | either |
| `m_nu` | sum of the neutrino masses, eV, or a list of masses (as in CCL) | 0 |
| `mass_split` | `"normal"`, `"inverted"` (three masses with the measured splittings), `"equal"` (three equal masses), `"single"` (one massive species), `"list"` (`m_nu=[m1, m2, m3]`): CCL's values and meanings | `"normal"` |
| `w0`, `wa` | dark energy, $w(a) = w_0 + w_a (1 - a)$ | $-1$, 0 |
| `Omega_k` | curvature, positive for an open universe | 0 |
| `Neff` | effective number of neutrino species, the massive ones included | 3.044 |
| `T_CMB` | CMB temperature today, K | 2.7255 |
| `T_ncdm` | temperature of the massive neutrinos, in units of $T_\mathrm{CMB}$ (as in CCL; massless species make up `Neff`) | 0.71637 |
| `Omega_g` | photon density today, in place of $T_\mathrm{CMB}$'s (as in CCL; background only) | from&nbsp;`T_CMB` |
| `matter` | `"total"` (all matter, as in CCL) or `"cb"` (cold dark matter and baryons) | `"total"` |
| `baryonic_effects` | a baryon model applied to the nonlinear spectrum, as in CCL | none |
| `extra_parameters` | CCL's dictionary: HMcode-2020's version and $\log_{10} T_\mathrm{AGN}$ | none |
| `mg_parametrization` | $\mu$–$\Sigma$ modified gravity, `bp.MuSigmaMG(mu_0, sigma_0)` | none |

## Backends

The linear spectrum comes from `transfer_function=`, the nonlinear one from `matter_power_spectrum=`. The growth
factor is always CCL's: the growth equation with the full background, massive neutrinos clustering.

### Linear spectrum

- `"emulator"`, the default: the shipped emulator set of CLASS, for every parameter above.
- `"eisenstein_hu"`, `"eisenstein_hu_nowiggles"`, `"bbks"`: CCL's analytic fits, for any cosmology as in CCL. The
  massive neutrinos count in $\Omega_m$ today, and the rest acts through the growth factor.
- `bp.emulator.load(...)`: another emulator set, or an emulator of $P(k, z)$ itself.
- A function `(k, a, cosmo) -> T`: your own, called as CCL's spectra are.

### Nonlinear spectrum

- `"halofit"`, the default: Takahashi et al. (2012) on the linear spectrum, as CCL has it, with Bird et al.'s
  neutrino terms and $w = w_0$ at every redshift.
- `"hmcode2020"`: HMcode-2020 in JAX, with its baryonic feedback set through `extra_parameters`, under CCL's keys.
- `bp.CosmicemuMTIIPk()`, `bp.CosmicemuMTIVPk()`: CCL's CosmicEmu (Mira-Titan II and IV) in JAX. Its data comes
  from pyccl.
- `bp.BaccoemuNonlinear()`: CCL's Baccoemu in JAX, whose linear spectrum is `bp.BaccoemuLinear()` and whose
  baryons are `bp.BaccoemuBaryons()`.
- `"linear"`: the linear spectrum, as in CCL.
- An emulator, or a function `(k, a, cosmo) -> P`: your own, a `Pk2D` included.

## How extensions work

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
  $\ln T$, learnt from pairs of CLASS runs, built with every set (`boltzemu.emulator.build`; how, in the
  [neutrino tutorial](../tutorials/emulation/05_neutrino_masses.ipynb)); they hardly depend on dark energy, so one
  correction serves every model.
- **One growth factor, CCL's.** With massive neutrinos the growth depends on scale. boltzemu, like CCL, has one
  growth factor, with the massive neutrinos clustering with the rest of the matter ($\tfrac{3}{2}\Omega_\mathrm{m}(a)$
  in the growth equation): `growth_factor`, `growth_factor_unnorm`, `growth_rate`, the tracers, and the bookkeeping of
  the emulators, which learn the rest of $\ln T(k, z)$, the true dependence on scale included. A transfer function
  that does not depend on time (Eisenstein-Hu, or one of your own) grows with this $D$, as in CCL.
- **The neutrinos' temperature.** `T_ncdm` is that of the massive species, as in CCL: each counts for
  $(T_\mathrm{ncdm}/T_0)^4$ in $N_\mathrm{eff}$, $T_0 = (4/11)^{1/3}$, and the massless ones make up the rest, which may
  not be negative (CCL's rule). Its default, 0.71637, is that of three species sharing $N_\mathrm{eff} = 3.044$ (CCL's
  is 0.71611). The emulators reach other values through a correction.
- **HMcode-2020.** Mead et al. (2021), computed in JAX on boltzemu's linear spectra (`backends.nonlinear.hmcode`),
  following Mead's reference implementation. It is chosen, with its baryonic feedback, by

    ```python
    cosmo = bp.Cosmology(
        ...,
        matter_power_spectrum="hmcode2020",
        extra_parameters={
            "hmcode2020": {
                "halofit_version": "mead2020_feedback",
                "HMCode_logT_AGN": 7.8,
            }
        },
    )
    ```

    The keys are CCL's; only the top key differs. CCL writes `"camb"` in both places because it runs CAMB, which
  boltzemu does not, so boltzemu refuses `"camb"` and says what to write instead. `HMCode_logT_AGN` can also be
  given directly, as a number of the cosmology, and differentiated. Tutorial
  [HMcode-2020](../tutorials/observables/08_hmcode.ipynb) compares it with CCL's (CAMB's).
- **The $A_s$ normalisation.** $A_s$ is defined outside the horizon, where the perturbations of the radiation,
  and of the massive neutrinos at their adiabatic sound speed, source the growth too: the amplitude today is that of
  this mode, and the time dependence that of the growth backend. Against CLASS, 0.01% in ΛCDM and 0.02% with massive
  neutrinos. With $w \neq -1$ CLASS's perturbations of the dark-energy fluid change the amplitude outside the
  horizon by a few tenths of a percent (0.7% for $w_0 = -0.9$): there, normalise with `sigma8`.
