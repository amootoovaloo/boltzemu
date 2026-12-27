# Changelog

## 0.0.1 (in development)

The first version. Its main parts, in the order they were built:

**Emulators of CLASS**

- The transfer function of CLASS for ΛCDM, massive neutrinos and $w_0 w_a$ dark energy, for all matter and for
  cold dark matter with baryons, from $z = 0$ to 10.
- Corrections for each neutrino hierarchy, for any list of masses, and for $N_\mathrm{eff}$ and $T_\mathrm{ncdm}$.
- Sets of emulators built and checked as a whole (`boltzemu-emulator set build`); a cosmology outside a set's box
  is refused, also inside `jit`.
- The growth factor always from the growth equation.

**CCL in JAX**

- CCL's names, signatures, units and defaults, checked against every public function, class and method of
  pyccl 3.3; CCL's own unit tests and benchmarks run on boltzemu.
- Distances, power spectra, `Pk2D`, tracers and angular spectra in Limber and beyond, correlation functions and
  covariances (Gaussian, connected non-Gaussian and super-sample).
- The halo model: mass functions, biases, concentrations and profiles of matter, galaxies, pressure, the CIB
  and alignments, with their spectra and trispectra.
- Eulerian and Lagrangian one-loop perturbation theory, the $\mu$–$\Sigma$ modified gravity, baryonic feedback.
- Halofit and HMcode-2020 in JAX; CosmicEmu, Baccoemu (with its hybrid Lagrangian bias) and the Dark Emulator.
- `bp.to_ccl`, the same universe in pyccl.

**Documentation**

- A guide, the API reference from the docstrings, and tutorials grouped by task, with CCL's own example notebooks
  run on both codes.
- Continuous integration: lint, quick tests and the strict documentation build on every push, the whole suite
  nightly.
