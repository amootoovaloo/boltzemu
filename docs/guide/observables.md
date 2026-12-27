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
| Distances, growth, densities | `comoving_radial_distance`, `angular_diameter_distance`, `growth_factor`, `omega_x`... | [distances](../tutorials/ccl_examples/01_distances.ipynb) |
| Angular spectra | `WeakLensingTracer`, `NumberCountsTracer`, `CMBLensingTracer`, `ISWTracer`, `tSZTracer`, `CIBTracer`, `angular_cl` | [angular spectra](../tutorials/ccl_examples/03_cells_correlations.ipynb), [beyond Limber](../tutorials/observables/04_beyond_limber.ipynb) |
| Tracers of one's own | `Tracer` and `add_tracer`, with CCL's arguments | below |
| Spectra of one's own | `Pk2D` (CCL's signature, from tables of $P(k, a)$), or any function `(k, a, cosmo) -> P`, as CCL's `Pk2D` is called; `linear_power`, `nonlin_power` evaluate either | [the emulators in CCL](../tutorials/observables/07_emulators_in_ccl.ipynb) |
| Correlation functions | `correlation`, `correlation_3d`, `correlation_multipole`, `correlation_pi_sigma` | [angular spectra and correlations](../tutorials/ccl_examples/03_cells_correlations.ipynb) |
| Halo model | `bp.halos`: mass functions, bias, concentrations, profiles, `halomod_power_spectrum`, trispectra, cluster counts and lensing; `get_delta_c`, `mass2radius_lagrangian` | [against CCL](../tutorials/observables/01_ccl_comparison.ipynb), [clusters](../tutorials/observables/06_clusters.ipynb) |
| Covariances | `angular_cl_cov_cNG`, `angular_cl_cov_SSC`, `sigma2_B_disc`, Gaussian covariances | [clusters](../tutorials/observables/06_clusters.ipynb) |
| Nonlinear bias, alignments | `bp.nl_pt.EulerianPTCalculator`, `bp.nl_pt.LagrangianPTCalculator`, `bp.nl_pt.BaccoLbiasCalculator` | [perturbation theory](../tutorials/observables/05_perturbation_theory.ipynb), [Lagrangian](../tutorials/observables/11_lagrangian_pt.ipynb), [Baccoemu](../tutorials/observables/12_baccoemu_dark_emulator.ipynb) |
| Baryons, modified gravity | `BaryonsvanDaalen19`, `BaryonsSchneider15`, `MuSigmaMG` | [modified gravity](../tutorials/observables/03_modified_gravity.ipynb) |
| Nonlinear $P(k)$ | halofit; HMcode-2020 and its baryonic feedback | [HMcode-2020](../tutorials/observables/08_hmcode.ipynb) |
| Others' emulators | CosmicEmu, Baccoemu (linear, nonlinear, baryons), the Mira-Titan and Dark Emulator mass functions | [Mira-Titan](../tutorials/observables/10_mira_titan.ipynb), [Baccoemu, Dark Emulator](../tutorials/observables/12_baccoemu_dark_emulator.ipynb) |

## Ingredients of one's own

As in CCL, the pieces can be one's own, and they stay differentiable.

**A tracer.** `bp.Tracer()` is a sum of terms, each added by `add_tracer` with CCL's arguments: a radial kernel
$(\chi, W)$, a transfer function in $a$, in $k$ or in both, the derivative of the Bessel function it carries and
its angular prefactor. A tracer of one's own mixes with the shipped ones in `angular_cl` and the covariances.

```python
tracer = bp.Tracer()
# galaxies with bias b(a)
tracer.add_tracer(cosmo, kernel=(chi, w), transfer_a=(a, b_of_a))
# their redshift-space distortions
tracer.add_tracer(cosmo, kernel=(chi, w), transfer_a=(a, -f_of_a), der_bessel=2)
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
        radius = self.mass_def.get_radius(cosmo, M, a) / a  # comoving
        return M[:, None] / (4 * jnp.pi * radius[:, None] * r[None, :] ** 2)


pk = bp.halos.halomod_power_spectrum(
    cosmo, hmc, k, a, Isothermal(mass_def="200m")
)
```

## Using pyccl itself

`bp.to_ccl(cosmo)` gives the same universe as a `pyccl.Cosmology`, with every parameter passed explicitly: CCL's
default neutrino temperature differs from boltzemu's. `bp.ccl_calculator(cosmo)` gives a `pyccl.CosmologyCalculator` on boltzemu's own linear and nonlinear
$P(k, z)$, so that any function of CCL runs on the emulators
([the emulators in CCL](../tutorials/observables/07_emulators_in_ccl.ipynb)).
