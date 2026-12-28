# Accuracy

Every number below is the largest difference from a reference, in percent. The emulators are compared with CLASS;
the observables with CCL given the same input, or with an exact calculation.

<div class="bz-nowrap" markdown>

| Quantity | Range | Reference | Largest difference |
|---|---|---|---|
| Linear $P(k, z)$ | <ul><li>$10^{-4} \le k \le 50\ \mathrm{Mpc}^{-1}$</li><li>$0 \le z \le 10$</li></ul> | CLASS | about 0.1% |
| Linear $P(k, z)$ from $A_s$ | <ul><li>$10^{-4} \le k \le 10\ \mathrm{Mpc}^{-1}$</li><li>$0 \le z \le 3$</li></ul> | CLASS | <ul><li>0.01% ($\Lambda$CDM)</li><li>0.02% (massive neutrinos)</li></ul> |
| Distances | $0.01 \le z \le 1000$ | CLASS | 0.0003% |
| Curvature | <ul><li>$\lvert\Omega_k\rvert \le 0.05$</li><li>$k > 10^{-3}\ \mathrm{Mpc}^{-1}$</li></ul> | CLASS | 0.03% |
| Other values of $T_\mathrm{CMB}$ |  | CLASS | 0.03% |
| Halofit | $10^{-3} \le k \le 30\ \mathrm{Mpc}^{-1}$ | <ul><li>CLASS</li><li>CCL</li></ul> | <ul><li>0.05%</li><li>0.006%</li></ul> |
| Growth factor and rate |  | CCL | 0.001% |
| HMcode-2020 | <ul><li>$10^{-3} \le k \le 10\ \mathrm{Mpc}^{-1}$</li><li>$0 \le z \le 2$</li></ul> | CCL with CAMB | <ul><li>0.13% ($\Lambda$CDM, feedback)</li><li>0.21% (massive neutrinos)</li></ul> |
| BBKS, Eisenstein & Hu (no wiggles) |  | CCL | 0.0001% |
| `CosmologyCalculator`, `Pk2D` | the same tables | CCL | $10^{-10}$% |
| CosmicEmu |  | CCL | 0.07% |
| Mira-Titan mass function |  | CCL | $10^{-7}$% |
| Baccoemu $P(k)$ |  | CCL | 0.02% |
| Baccoemu baryonic boost |  | CCL | $10^{-7}$% |
| Baccoemu hybrid bias |  | <ul><li>baccoemu</li><li>CCL</li></ul> | <ul><li>$1.4 \times 10^{-4}$%</li><li>0.04%</li></ul> |
| Dark Emulator mass function |  | CCL | 0.005% |
| Lagrangian PT |  | <ul><li>velocileptors</li><li>CCL</li></ul> | <ul><li>$10^{-6}$%</li><li>$7 \times 10^{-4}$%</li></ul> |
| $C_\ell$ of shear and galaxies | $10 \le \ell \le 3000$ | CCL | 0.07% |
| $C_\ell$ with RSD | $20 \le \ell \le 300$ | CCL's exact integral | 0.4% |
| Correlation functions |  | exact integral | 0.03% of the largest |
| Trispectrum, 2 to 4 halos |  | exact integral | 0.002% |
| Connected covariance |  | exact calculation | 0.2% |
| Cluster counts |  | CCL | 0.024% |

</div>

The linear spectrum is checked across the four models in [the ΛCDM emulator](../tutorials/emulation/01_emulator.ipynb)
and [neutrinos, dark energy](../tutorials/emulation/02_emulator_extensions.ipynb). Normalised by $A_s$ it is closer
still; with $w \neq -1$, normalise by $\sigma_8$ instead. CosmicEmu covers Mira-Titan II and IV; the $C_\ell$ of
galaxies include their clustering and magnification.

The [checks against CLASS](../tutorials/checks/01_against_class.ipynb) and the [checks against
CCL](../tutorials/checks/02_against_ccl.ipynb) measure these numbers again, together with the speed of each
calculation, and run CCL's own tests and benchmarks on boltzemu.
