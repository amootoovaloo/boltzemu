# boltzemu

The linear matter power spectrum from neural networks: physics-informed networks for the growth
factor, and emulators of CLASS's transfer function, for ΛCDM, massive neutrinos and w0-wa dark
energy, for cold dark matter and baryons or all matter, at 0 <= z <= 10; and on top of them what CCL
is used for (distances, halofit, Limber angular spectra of shear and galaxy clustering, correlation
functions, Gaussian covariances), all differentiable. See `plan.md`.

```python
import boltzemu as bp

cosmo = bp.Cosmology(omega_cdm=0.12, omega_b=0.0224, h=0.67, n_s=0.965, sigma8=0.81,
                     transfer="emulator", growth="pinn")
pk = cosmo.linear_power(k, z)

# massive neutrinos, w0 and wa: the networks are chosen from the cosmology; matter="total" gives the
# spectrum of all matter (sigma8 is then that of all matter), the default "cb" that of CDM and baryons
cosmo = bp.Cosmology(omega_cdm=0.12, omega_b=0.0224, h=0.67, n_s=0.965, sigma8=0.81,
                     m_nu=0.15, n_massive_nu=3, w0=-0.9, wa=-0.5,
                     transfer="emulator", growth="pinn", matter="total")

# observables: distances, nonlinear P(k), tracers and angular spectra, correlation functions
d_l = bp.distances.luminosity_distance(cosmo, a)
pnl = cosmo.nonlinear_power(k, z)
tracers = [bp.NumberCounts(z_n, n_lens, bias, rsd=True), bp.WeakLensing(z_n, n_source, ia_amplitude=a_ia)]
cl = bp.angular_cl_matrix(cosmo, tracers, ell)                      # (2, 2, n_ell); jax.jacfwd works on it
xi_plus = bp.correlations.angular_correlation(ell, cl[1, 1], theta_deg, "GG+")
```

- `src/boltzemu/`: the package; `emulation/` trains and stores the networks, `observables/` holds what is built on `Cosmology` (following CCL). `experiments/` (notebooks) and `tests/` are split the same way. Tests: `uv run --extra dev --extra class pytest` (CCL and CLASS are the references). Lint (package, tests, scripts and notebooks; settings in `pyproject.toml`): `uvx ruff check`.
- Emulators (`--model lcdm`, `nu`, `nu_w` or `nu_w0wa`): `uv run --extra class python scripts/generate_class_data.py --model nu`,
  then `uv run python scripts/train_emulator.py --model nu`. Growth networks: `uv run python scripts/train_growth.py --model nu`.
  Training settings: `src/boltzemu/emulation/config.py` (pydantic), overridden by a TOML file with `--config configs/nu_w0wa.toml`.
