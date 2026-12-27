# Observables

`boltzemu.jaxccl` follows CCL's layout and names, and its functions are also at the top level: `bp.angular_cl`,
`bp.comoving_radial_distance`, `bp.halos.HMCalculator`... The differences from CCL:

- everything takes the scale factor $a$, as in CCL, and `Cosmology` has CCL's methods
  (`cosmo.linear_matter_power(k, a)`, `cosmo.growth_factor(a)`...);
- the spectrum is that of `cosmo.matter` (`"cb"` or `"total"`), rather than a `p_of_k_a` argument; `p_of_k_a=`
  passes any spectrum of one's own;
- angular spectra use the Limber approximation unless `l_limber=` is given.

| Topic | Functions | Tutorial |
|---|---|---|
| Distances, growth, densities | `comoving_radial_distance`, `angular_diameter_distance`, `growth_factor`, `omega_x`... | [observables](../tutorials/jaxccl/01_observables.ipynb) |
| Angular spectra | `WeakLensingTracer`, `NumberCountsTracer`, `CMBLensingTracer`, `ISWTracer`, `tSZTracer`, `CIBTracer`, `angular_cl` | [observables](../tutorials/jaxccl/01_observables.ipynb), [beyond Limber](../tutorials/jaxccl/05_beyond_limber.ipynb) |
| Tracers of one's own | `Tracer().add_tracer(cosmo, kernel=, transfer_a=, transfer_k=, transfer_ka=, der_bessel=, der_angles=)`, CCL's | below |
| Spectra of one's own | `Pk2D` (CCL's signature, from tables of $P(k, a)$), or any function `(k, a, cosmo) -> P`, as CCL's `Pk2D` is called; `linear_power`, `nonlin_power` evaluate either | [the emulators in CCL](../tutorials/jaxccl/08_emulators_in_ccl.ipynb) |
| Correlation functions | `correlation`, `correlation_3d`, `correlation_multipole`, `correlation_pi_sigma` | [observables](../tutorials/jaxccl/01_observables.ipynb) |
| Halo model | `bp.halos`: mass functions, bias, concentrations, profiles, `halomod_power_spectrum`, trispectra, cluster counts and lensing; `get_delta_c`, `mass2radius_lagrangian` | [against CCL](../tutorials/jaxccl/02_ccl_comparison.ipynb), [clusters](../tutorials/jaxccl/07_clusters.ipynb) |
| Covariances | `angular_cl_cov_cNG`, `angular_cl_cov_SSC`, `sigma2_B_disc`, Gaussian covariances | [clusters](../tutorials/jaxccl/07_clusters.ipynb) |
| Nonlinear bias, alignments | `bp.nl_pt.EulerianPTCalculator`, `bp.nl_pt.LagrangianPTCalculator`, `bp.nl_pt.BaccoLbiasCalculator` | [perturbation theory](../tutorials/jaxccl/06_perturbation_theory.ipynb), [Lagrangian](../tutorials/jaxccl/12_lagrangian_pt.ipynb), [Baccoemu](../tutorials/jaxccl/13_baccoemu_dark_emulator.ipynb) |
| Baryons, modified gravity | `BaryonsvanDaalen19`, `BaryonsSchneider15`, `MuSigmaMG` | [modified gravity](../tutorials/jaxccl/04_modified_gravity.ipynb) |
| Nonlinear $P(k)$ | halofit; HMcode-2020 and its baryonic feedback (`matter_power_spectrum="hmcode2020"`, `extra_parameters`) | [HMcode-2020](../tutorials/jaxccl/09_hmcode.ipynb) |
| Others' emulators | CosmicEmu, Baccoemu (linear, nonlinear, baryons), the Mira-Titan and Dark Emulator mass functions | [Mira-Titan](../tutorials/jaxccl/11_mira_titan.ipynb), [Baccoemu, Dark Emulator](../tutorials/jaxccl/13_baccoemu_dark_emulator.ipynb) |

## Ingredients of one's own

As in CCL, the pieces can be one's own, and they stay differentiable.

**A tracer.** `bp.Tracer()` is a sum of terms, each added by `add_tracer` with CCL's arguments: a radial kernel
$(\chi, W)$, a transfer function in $a$, in $k$ or in both, the derivative of the Bessel function it carries and
its angular prefactor. A tracer of one's own mixes with the shipped ones in `angular_cl` and the covariances.

```python
tracer = bp.Tracer()
tracer.add_tracer(cosmo, kernel=(chi, w), transfer_a=(a, b_of_a))           # galaxies with bias b(a)
tracer.add_tracer(cosmo, kernel=(chi, w), transfer_a=(a, -f_of_a), der_bessel=2)  # their RSD
cl = bp.angular_cl(cosmo, tracer, tracer, ell)
```

For `der_bessel=2`, redshift-space distortions, boltzemu's Limber form differs from CCL's on purpose. Against the
exact integral, CCL's Limber form of redshift-space distortions alone is about 12 times too low, while boltzemu's
is within 3% at $\ell \ge 100$; the exact integrals of the two codes agree to 0.4%.

**A halo profile, mass function, bias or concentration.** Subclass `bp.halos.HaloProfile` (or
`HaloProfileMatter`, `HaloProfilePressure`, `HaloProfileCIB`) and define `_real(cosmo, r, M, a)`: its Fourier
transform follows by FFTLog, within 0.1% of the analytic NFW wherever the transform is above 1% of the mass. Or
define `_fourier(cosmo, k, M, a)` directly. Likewise `MassFunc` takes `_get_fsigma(cosmo, sigM, a, lnM)`,
`HaloBias` takes `_get_bsigma(cosmo, sigM, a)` and `Concentration` takes `_concentration(cosmo, M, a)`.

```python
class Isothermal(bp.halos.HaloProfileMatter):
    truncated: bool = True

    def _real(self, cosmo, r, M, a):
        radius = self.mass_def.get_radius(cosmo, M, a) / a         # comoving
        return M[:, None] / (4 * jnp.pi * radius[:, None] * r[None, :] ** 2)

pk = bp.halos.halomod_power_spectrum(cosmo, hmc, k, a, Isothermal(mass_def="200m"))
```

## Using pyccl itself

`bp.to_ccl(cosmo)` gives the same universe as a `pyccl.Cosmology`, with every parameter passed explicitly: CCL's
default neutrino temperature differs from boltzemu's. `bp.ccl_calculator(cosmo)` gives a `pyccl.CosmologyCalculator` on boltzemu's own linear and nonlinear
$P(k, z)$, so that any function of CCL runs on the emulators
([the emulators in CCL](../tutorials/jaxccl/08_emulators_in_ccl.ipynb)).
