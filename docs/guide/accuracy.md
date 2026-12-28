# Accuracy

Every number below is the largest difference from a reference, in percent. The emulators are compared with CLASS;
the observables with CCL given the same input, or with an exact calculation.

| Quantity | Reference | Largest difference |
|---|---|---|
| Linear $P(k, z)$, $10^{-4} \le k \le 50$ Mpc$^{-1}$, $0 \le z \le 10$ | CLASS | about 0.1% ([ΛCDM](../tutorials/emulation/01_emulator.ipynb), [neutrinos and dark energy](../tutorials/emulation/02_emulator_extensions.ipynb)) |
| Linear $P(k, z)$ normalised by $A_s$, $10^{-4} \le k \le 10$ Mpc$^{-1}$, $0 \le z \le 3$ | CLASS | 0.01% (ΛCDM), 0.02% (massive neutrinos); with $w \neq -1$, normalise by $\sigma_8$ |
| Distances, $0.01 \le z \le 1000$ | CLASS | 0.0003% |
| Curvature, $\lvert\Omega_k\rvert \le 0.05$, $k > 10^{-3}$ Mpc$^{-1}$ | CLASS | 0.03% |
| Other values of $T_\mathrm{CMB}$ | CLASS | 0.03% |
| Halofit, $10^{-3} \le k \le 30$ Mpc$^{-1}$ | CLASS; CCL | 0.05%; 0.006% |
| Growth factor and growth rate | CCL | 0.001% |
| HMcode-2020, $10^{-3} \le k \le 10$ Mpc$^{-1}$, $0 \le z \le 2$ | CCL with CAMB | 0.13% (ΛCDM, with feedback); 0.21% (massive neutrinos) |
| BBKS and Eisenstein & Hu without wiggles | CCL | 0.0001% |
| `CosmologyCalculator` and `Pk2D` on the same tables | CCL | $10^{-10}$% (the same splines) |
| CosmicEmu (Mira-Titan II and IV) | CCL | 0.07% |
| Mira-Titan mass function | CCL | $10^{-7}$% |
| Baccoemu: linear and nonlinear $P(k)$; baryonic boost | CCL | 0.02%; $10^{-7}$% |
| Baccoemu hybrid Lagrangian bias | baccoemu; CCL | $1.4 \times 10^{-4}$%; 0.04% |
| Dark Emulator mass function | CCL | 0.005% |
| Lagrangian perturbation theory | velocileptors; CCL | $10^{-6}$%; $7 \times 10^{-4}$% |
| $C_\ell$ of shear, clustering and magnification, $10 \le \ell \le 3000$ | CCL | 0.07% |
| $C_\ell$ with redshift-space distortions, $20 \le \ell \le 300$ | CCL's&nbsp;exact&nbsp;calculation | 0.4% |
| Correlation functions | exact integral | 0.03% of the largest value |
| Trispectrum of two to four halos | exact integral | 0.002% |
| Connected covariance | exact calculation | 0.2% |
| Cluster counts | CCL | 0.024% |

The [checks against CLASS](../tutorials/checks/01_against_class.ipynb) and the [checks against
CCL](../tutorials/checks/02_against_ccl.ipynb) measure these numbers again, together with the speed of each
calculation, and run CCL's own tests and benchmarks on boltzemu.
