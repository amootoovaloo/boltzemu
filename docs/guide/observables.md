# Observables

`boltzemu.jaxccl` follows CCL's layout and names, and its functions are also at the top level: `bp.angular_cl`,
`bp.comoving_radial_distance`, `bp.halos.HMCalculator`... The differences from CCL:

- `Cosmology` methods take $z$, the functions take $a$, as in CCL;
- the spectrum is that of `cosmo.matter` (`"cb"` or `"total"`), rather than a `p_of_k_a` argument; `p_of_k_a=`
  passes any spectrum of one's own;
- angular spectra use the Limber approximation unless `l_limber=` is given.

| Topic | Functions | Tutorial |
|---|---|---|
| Distances, growth, densities | `comoving_radial_distance`, `angular_diameter_distance`, `growth_factor`, `omega_x`... | [observables](../tutorials/jaxccl/01_observables.ipynb) |
| Angular spectra | `WeakLensingTracer`, `NumberCountsTracer`, `CMBLensingTracer`, `ISWTracer`, `tSZTracer`, `CIBTracer`, `angular_cl` | [observables](../tutorials/jaxccl/01_observables.ipynb), [beyond Limber](../tutorials/jaxccl/05_beyond_limber.ipynb) |
| Spectra of one's own | `Pk2D` (CCL's signature, from tables of $P(k, a)$), or any function `(cosmo, k, z) -> P` | [the emulators in CCL](../tutorials/jaxccl/08_emulators_in_ccl.ipynb) |
| Correlation functions | `correlation`, `correlation_3d`, `correlation_multipole`, `correlation_pi_sigma` | [observables](../tutorials/jaxccl/01_observables.ipynb) |
| Halo model | `bp.halos`: mass functions, bias, concentrations, profiles, `halomod_power_spectrum`, trispectra, cluster counts and lensing | [against CCL](../tutorials/jaxccl/02_ccl_comparison.ipynb), [clusters](../tutorials/jaxccl/07_clusters.ipynb) |
| Covariances | `angular_cl_cov_cNG`, `angular_cl_cov_SSC`, `sigma2_B_disc`, Gaussian covariances | [clusters](../tutorials/jaxccl/07_clusters.ipynb) |
| Nonlinear bias, alignments | `bp.nl_pt.EulerianPTCalculator` | [perturbation theory](../tutorials/jaxccl/06_perturbation_theory.ipynb) |
| Baryons, modified gravity | `BaryonsvanDaalen19`, `BaryonsSchneider15`, `MuSigmaMG` | [modified gravity](../tutorials/jaxccl/04_modified_gravity.ipynb) |

## Using pyccl itself

`bp.to_ccl(cosmo)` gives the same universe as a `pyccl.Cosmology`, with every parameter passed explicitly: CCL's
defaults differ from boltzemu's for the neutrino mass split (`"normal"` against `"equal"`) and the neutrino
temperature. `bp.ccl_calculator(cosmo)` gives a `pyccl.CosmologyCalculator` on boltzemu's own linear and nonlinear
$P(k, z)$, so that any function of CCL runs on the emulators
([the emulators in CCL](../tutorials/jaxccl/08_emulators_in_ccl.ipynb)).
