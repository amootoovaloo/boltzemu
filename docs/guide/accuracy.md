# Accuracy

Every comparison is a percentage error. The emulators are compared with CLASS's own $P(k, z)$; the observables with
CCL given the same spectra, or with a brute-force calculation where CCL is not accurate enough.

| Quantity | Reference | Largest error |
|---|---|---|
| Linear $P(k, z)$, emulators, $10^{-4} \le k \le 50$ Mpc⁻¹, $0 \le z \le 10$ | CLASS | about 0.1% ([ΛCDM](../tutorials/emulation/01_emulator.ipynb), [neutrinos and dark energy](../tutorials/emulation/02_emulator_extensions.ipynb)) |
| Normalisation by $A_s$, $10^{-4} \le k \le 10$ Mpc⁻¹, $0 \le z \le 3$ | CLASS | 0.01% (ΛCDM), 0.02% (massive neutrinos); $w \neq -1$: 0.4-0.7%, normalise with $\sigma_8$ |
| Distances, $0.01 \le z \le 1000$, any curvature, $N_\mathrm{eff}$, $T_\mathrm{CMB}$, hierarchy | CLASS | 0.0003% |
| Curvature, $\lvert\Omega_k\rvert \le 0.05$, $k > 10^{-3}$ Mpc⁻¹ | CLASS | 0.03% |
| $T_\mathrm{CMB}$ (rescaling) | CLASS | 0.03% |
| Halofit on the emulator, $10^{-3} \le k \le 30$ Mpc⁻¹ | CLASS | 0.05% (curved: 0.1%); with massive neutrinos (all matter) or $w_a \neq 0$, where boltzemu follows CCL's halofit: CCL, 0.006% on the same linear spectrum |
| Growth factor and rate, any split | CCL | 0.001% |
| HMcode-2020, the boost $P_\mathrm{NL}/P_\mathrm{L}$, $10^{-3} \le k \le 10$ Mpc⁻¹, $0 \le z \le 2$ | CCL with CAMB | 0.06-0.13% (ΛCDM, feedback included); 0.14-0.21% with massive neutrinos |
| BBKS and Eisenstein-Hu without wiggles, linear $P(k)$ | CCL | 0.0001% |
| `CosmologyCalculator` on the same tables | CCL's calculator | 0.06% (the two codes' splines) |
| CosmicEmu (Mira-Titan II, IV): the emulator's table; between its redshifts | CCL | $10^{-7}$%; 0.07% (splines) |
| Mira-Titan mass function (`MassFuncBocquet20`) | CCL | $10^{-7}$% |
| Baccoemu: linear and nonlinear $P(k)$; baryonic boost | CCL | 0.02% (CCL's spline in $a$); $10^{-7}$% |
| Baccoemu hybrid Lagrangian bias: the fifteen spectra; galaxy spectra at the table's $k$ | baccoemu; CCL | $1.4 \times 10^{-4}$%; $6 \times 10^{-4}$% of the largest (between the table's $k$, 0.04%: the splines) |
| Dark Emulator mass function (`MassFuncNishimichi19`) | CCL | 0.005% |
| Lagrangian PT: the twelve spectra; galaxy spectra | velocileptors; CCL | $10^{-6}$%; $7 \times 10^{-4}$% of the largest |
| HMcode-2020 at many redshifts (an angular spectrum's 600) | HMcode at each | 0.01% (the boost interpolated in $z$) |
| $C_\ell$ of shear, clustering, magnification, $10 \le \ell \le 3000$ | CCL | 0.07% |
| $C_\ell$ with redshift-space distortions (Limber), $20 \le \ell \le 300$ | CCL's exact integral | 0.4% (CCL's own Limber form: 5%) |
| Correlation functions | brute force | 0.03% of the largest value |
| Trispectrum of 2 to 4 halos | brute force | 0.002% |
| Connected covariance, default table | projection without a table | 0.2% on the diagonal |
| Cluster counts | CCL | 0.024% |

Where CCL itself is off, the tests and tutorials say so: the lensing kernels without Limber at $\ell = 2$, the
FFTLog transform of the Einasto profile, the trispectrum when its profiles differ, the diagonal of the full connected
covariance, and the comoving volume of a curved universe.

The [checks against CLASS](../tutorials/checks/01_against_class.ipynb) and the [checks against
CCL](../tutorials/checks/02_against_ccl.ipynb) measure these numbers afresh, together with the time each calculation
takes once compiled, and run CCL's own tests and benchmarks on boltzemu.
