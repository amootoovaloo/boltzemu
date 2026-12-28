# Observables

`boltzemu.jaxccl` follows CCL's layout and names, and its functions are also at the top level: `bp.angular_cl`,
`bp.comoving_radial_distance`, `bp.halos.HMCalculator`... The differences from CCL:

- everything takes the scale factor $a$, as in CCL, and `Cosmology` has CCL's methods
  (`cosmo.linear_matter_power(k, a)`, `cosmo.growth_factor(a)`...);
- the spectrum is that of `cosmo.matter` (`"cb"` or `"total"`), rather than a `p_of_k_a` argument; `p_of_k_a=`
  passes any spectrum of one's own;
- angular spectra use the Limber approximation unless `l_limber=` is given.

<div class="bz-first" markdown>

| Topic | Functions | Tutorial |
|---|---|---|
| Distances, growth, densities | <ul><li>`comoving_radial_distance`</li><li>`angular_diameter_distance`</li><li>`growth_factor`</li><li>`omega_x`</li><li>and CCL's others</li></ul> | <ul><li>[distances](../tutorials/ccl_examples/01_distances.ipynb)</li></ul> |
| Angular spectra | <ul><li>`WeakLensingTracer`</li><li>`NumberCountsTracer`</li><li>`CMBLensingTracer`</li><li>`ISWTracer`</li><li>`tSZTracer`</li><li>`CIBTracer`</li><li>`angular_cl`</li></ul> | <ul><li>[angular spectra](../tutorials/ccl_examples/03_cells_correlations.ipynb)</li><li>[beyond Limber](../tutorials/observables/04_beyond_limber.ipynb)</li></ul> |
| Tracers of one's own | <ul><li>`Tracer`</li><li>`add_tracer` with CCL's arguments</li></ul> | <ul><li>[ingredients of one's own](#ingredients-of-ones-own)</li></ul> |
| Spectra of one's own | <ul><li>`Pk2D` from tables of $P(k, a)$</li><li>any function `(k, a, cosmo) -> P`</li><li>`linear_power`</li><li>`nonlin_power`</li></ul> | <ul><li>[the emulators in CCL](../tutorials/observables/07_emulators_in_ccl.ipynb)</li></ul> |
| Correlation functions | <ul><li>`correlation`</li><li>`correlation_3d`</li><li>`correlation_multipole`</li><li>`correlation_pi_sigma`</li></ul> | <ul><li>[angular spectra and correlations](../tutorials/ccl_examples/03_cells_correlations.ipynb)</li></ul> |
| Halo model, `bp.halos` | <ul><li>mass functions</li><li>halo bias</li><li>concentrations</li><li>profiles</li><li>`halomod_power_spectrum`</li><li>trispectra</li><li>cluster counts</li><li>cluster lensing</li><li>`get_delta_c`</li><li>`mass2radius_lagrangian`</li></ul> | <ul><li>[against CCL](../tutorials/observables/01_ccl_comparison.ipynb)</li><li>[clusters](../tutorials/observables/06_clusters.ipynb)</li></ul> |
| Covariances | <ul><li>`angular_cl_cov_cNG`</li><li>`angular_cl_cov_SSC`</li><li>`sigma2_B_disc`</li><li>Gaussian covariances</li></ul> | <ul><li>[clusters](../tutorials/observables/06_clusters.ipynb)</li></ul> |
| Nonlinear bias, alignments | <ul><li>`bp.nl_pt.EulerianPTCalculator`</li><li>`bp.nl_pt.LagrangianPTCalculator`</li><li>`bp.nl_pt.BaccoLbiasCalculator`</li></ul> | <ul><li>[perturbation theory](../tutorials/observables/05_perturbation_theory.ipynb)</li><li>[Lagrangian](../tutorials/observables/11_lagrangian_pt.ipynb)</li><li>[Baccoemu](../tutorials/observables/12_baccoemu_dark_emulator.ipynb)</li></ul> |
| Baryons, modified gravity | <ul><li>`BaryonsvanDaalen19`</li><li>`BaryonsSchneider15`</li><li>`MuSigmaMG`</li></ul> | <ul><li>[modified gravity](../tutorials/observables/03_modified_gravity.ipynb)</li></ul> |
| Nonlinear $P(k)$ | <ul><li>halofit</li><li>HMcode-2020 and its baryonic feedback</li></ul> | <ul><li>[HMcode-2020](../tutorials/observables/08_hmcode.ipynb)</li></ul> |
| Others' emulators | <ul><li>CosmicEmu</li><li>Baccoemu linear spectrum</li><li>Baccoemu nonlinear spectrum</li><li>Baccoemu baryons</li><li>Mira-Titan mass function</li><li>Dark Emulator mass function</li></ul> | <ul><li>[Mira-Titan](../tutorials/observables/10_mira_titan.ipynb)</li><li>[Baccoemu](../tutorials/observables/12_baccoemu_dark_emulator.ipynb)</li><li>[Dark Emulator](../tutorials/observables/12_baccoemu_dark_emulator.ipynb)</li></ul> |

</div>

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
