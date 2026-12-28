# API reference

Generated from the docstrings. `import boltzemu as bp` exposes the `Cosmology`, the CCL port at the top level
(`bp.angular_cl`, `bp.halos`, ...) and the emulators (`bp.emulator`). The names are CCL's, so a call that works
in CCL works here with `bp` in place of `ccl`.

<div class="bz-first" markdown>

| Page | What it covers | Start with |
|---|---|---|
| [Cosmology](cosmology.md) | The parameters, CCL's methods and the tabulated mode | `bp.Cosmology`, `bp.CosmologyCalculator` |
| [Background and neutrinos](background.md) | The expansion, the radiation and the neutrino masses | `bp.neutrinos.nu_masses` |
| [Constants](constants.md) | Every fixed number, grouped by topic | `bp.constants` |
| [Emulators](emulator.md) | Loading, describing and building sets of emulators | `bp.emulator.load` |
| [Nonlinear spectra](nonlinear.md) | Halofit, HMcode-2020, CosmicEmu and Baccoemu | `bp.BaccoemuNonlinear`, `bp.CosmicemuMTIVPk` |
| [Using pyccl](pyccl_bridge.md) | A pyccl cosmology on boltzemu's spectra | `bp.to_ccl` |
| [CCL's functions](jaxccl/names.md) | CCL's names for spectra, growth, tracers, $C_\ell$ and correlations | `bp.angular_cl`, `bp.WeakLensingTracer` |
| [Distances](jaxccl/distances.md) | Distances, the expansion rate and the growth | `bp.comoving_radial_distance`, `bp.growth_factor` |
| [Power spectra](jaxccl/power.md) | The matter spectra and two-dimensional tables | `bp.linear_matter_power`, `bp.Pk2D` |
| [Angular spectra](jaxccl/cells.md) | Tracers and $C_\ell$, in Limber and beyond | `bp.WeakLensingTracer`, `bp.angular_cl` |
| [Correlation functions](jaxccl/correlations.md) | Angular and three-dimensional correlations | `bp.correlation`, `bp.correlation_3d` |
| [Covariances](jaxccl/covariances.md) | Gaussian, connected non-Gaussian and super-sample terms | `bp.covariances.gaussian_covariance` |
| [Halo model](jaxccl/halos.md) | Mass functions, biases, profiles and halo-model spectra | `bp.halos.HMCalculator` |
| [Perturbation theory](jaxccl/nl_pt.md) | Eulerian and Lagrangian one-loop spectra | `bp.nl_pt.EulerianPTCalculator` |
| [Baryons and modified gravity](jaxccl/other.md) | Baryonic feedback and the $\mu$–$\Sigma$ model | `bp.baryons.BaryonsSchneider15` |

</div>

Each page opens with a table of its classes and functions, each with its one-line summary.
