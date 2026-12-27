# How boltzemu differs from CCL

boltzemu follows CCL: the same names, the same units, the same scale factor $a$ and the same physics, so a CCL
script runs with `bp` in place of `ccl` and gives the same numbers. This page lists where the two part, each
checked against an exact result: a brute-force integral, an analytic transform or CCL's own exact method.

## By design

<div class="bz-nowrap" markdown>

| | CCL | boltzemu |
|---|---|---|
| Language | C and NumPy | JAX: `jit`, `grad` and `vmap` apply to every parameter, of the cosmology and of the tracers |
| Linear spectrum | CLASS, CAMB or a fit | the emulators of CLASS, in milliseconds; the fits are there too |
| Nonlinear spectrum | halofit, or HMcode from CAMB | halofit and HMcode-2020, both in JAX, at every $k$ |
| Massive neutrinos | one spectrum, of all matter, for every tracer | all matter by default; with `matter="cb"`, galaxies trace cold dark matter and baryons |
| Halo-model galaxies | the plain product of profiles by default | the galaxies' own pairing, `Profile2ptHOD`, by default |
| Limber integral | adaptive quadrature to a tolerance | a fixed grid, the same at every call, so it can be compiled |
| Correlation functions | FFTLog or the Bessel integral | the Bessel integral, whichever method is named |

</div>

## More accurate

<div class="bz-nowrap" markdown>

| Where | boltzemu |
|---|---|
| Redshift-space distortions in Limber | within 3% of the exact integral at $\ell \ge 100$, with the recurrence of Padmanabhan et al. (2007) |
| Exact integral beyond Limber | correct from $\ell = 2$, with a growth that depends on $k$ |
| Comoving volume of a curved universe | its closed form, 0.0002% from the direct integral |
| Trispectrum of two and three halos | each profile in its place: 0.002% from brute force |
| Diagonal of the cNG covariance | 0.2% from the trispectrum projected without a table |
| Fourier transforms of halo profiles | Einasto from its exact transform; FFTLog for a profile of one's own, 0.1% from the analytic NFW |
| One-loop perturbation theory | direct integrals, 0.1% at any sampling |
| Angular spectra of tSZ and CIB | a redshift grid that resolves $z = 0$: 0.01% at $\ell = 10$ |
| Halo-model spectra beyond their table | a power law in $\ln P$: 0.02% from the extended table |
| Ages on a tabulated background | integrated over the table: 0.0007% from the parameters' own |

</div>

## The same numbers as CCL

Where CCL makes a choice that differs from a paper or from CLASS, boltzemu follows CCL, so that the two codes
agree. Halofit takes $w_0$ at every redshift and Bird et al.'s neutrino term as CCL writes it. The growth factor
with massive neutrinos is CCL's, and `clustering="cb"` gives that of cold dark matter and baryons. The
Eisenstein & Hu fit keeps the paper's equations, and with CCL's two changes made the two codes agree to
$10^{-4}$%.

The [CCL examples](../tutorials/ccl_examples/01_distances.ipynb) run CCL's own notebooks on both codes, side by
side.
