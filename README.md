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

# curvature, N_eff, T_CMB and neutrino hierarchies (CCL's names), with the growth equation
cosmo = bp.Cosmology(omega_cdm=0.12, omega_b=0.0224, h=0.67, n_s=0.965, sigma8=0.81,
                     m_nu=0.12, mass_split="normal", Omega_k=0.01, N_eff=3.2, T_CMB=2.7255,
                     transfer="emulator", growth="ode")

# observables, with CCL's names and signatures (code written for CCL runs with bp in place of ccl)
cosmo = bp.Cosmology(Omega_c=0.27, Omega_b=0.05, h=0.67, n_s=0.965, sigma8=0.81,   # or omega_cdm, omega_b (Omega h^2)
                     transfer="emulator", growth="pinn")
d_l = bp.luminosity_distance(cosmo, a)
pnl = bp.nonlin_matter_power(cosmo, k, a)
shear = bp.WeakLensingTracer(cosmo, dndz=(z_n, n_source), ia_bias=(z_n, a_ia))
counts = bp.NumberCountsTracer(cosmo, has_rsd=True, dndz=(z_n, n_lens), bias=(z_n, bias))
cl = bp.angular_cl(cosmo, counts, shear, ell)
xi_plus = bp.correlation(cosmo, ell=ell, C_ell=bp.angular_cl(cosmo, shear, shear, ell), theta=theta_deg, type="GG+")

# a spectrum of one's own or baryonic feedback, CMB lensing, ISW
cl_kk = bp.angular_cl(cosmo, bp.CMBLensingTracer(cosmo), shear, ell, p_of_k_a=bp.BaryonsvanDaalen19(fbar=0.7))

# halo model and non-Gaussian covariances (masses in M_sun); galaxies with bp.halos.HaloProfileHOD
hmc = bp.halos.HMCalculator(mass_function=bp.halos.MassFuncTinker08(mass_def="200m"),
                            halo_bias=bp.halos.HaloBiasTinker10(mass_def="200m"), mass_def="200m")
nfw = bp.halos.HaloProfileNFW(mass_def="200m", concentration=bp.halos.ConcentrationDuffy08(mass_def="200m"))
p_hm = bp.halos.halomod_power_spectrum(cosmo, hmc, k, a, nfw)
cov_cng = bp.angular_cl_cov_cNG(cosmo, shear, shear, ell=ell, t_of_kk_a=bp.halos.halomod_Tk3D_cNG(cosmo, hmc, nfw),
                                fsky=0.3)                                         # one to four halos
cov_ssc = bp.angular_cl_cov_SSC(cosmo, shear, shear, ell=ell, t_of_kk_a=bp.halos.halomod_Tk3D_SSC(cosmo, hmc, nfw),
                                fsky=0.3)

# boltzemu's own forms: all tracer pairs at once (jax.jacfwd works on it)
cl_matrix = bp.angular_cl_matrix(cosmo, [counts, shear], ell)        # (2, 2, n_ell)
```

- CPU or GPU: `bp.set_device("cpu" | "gpu" | "auto")` (default "auto": the GPU if there is one), `bp.on_device(...)`
  for one block, or `BOLTZEMU_DEVICE=cpu` without changing code. A GPU needs `uv sync --extra gpu` (CUDA 12, Linux).
  Batch cosmologies with `jax.vmap`; `uv run python scripts/benchmark.py --device gpu --batch 1 64 1024 8192` times it.
- Every feature is compared with CCL in `tutorials/jaxccl/02_ccl_comparison.ipynb` and
  `03_gas_dust_alignments.ipynb` (thermal SZ, CIB, satellite alignments), and in the tests.
- Perturbation theory, as CCL's `nl_pt`: nonlinear galaxy bias and TATT alignments at one loop,
  `bp.nl_pt.EulerianPTCalculator` (`tutorials/jaxccl/06_perturbation_theory.ipynb`; no FAST-PT needed).
- Clusters: `hmc.number_counts(cosmo, selection=...)`, and the lensing by one halo, `nfw.shear(cosmo, r, m, a_lens=..., a_source=...)`
  (`tutorials/jaxccl/07_clusters.ipynb`, with the trispectrum of one to four halos).
- Modified gravity (mu-Sigma), as in CCL: `bp.Cosmology(..., mg_parametrization=bp.MuSigmaMG(mu_0=0.1, sigma_0=0.05))`;
  `mu_0` needs `growth="ode"` (`tutorials/jaxccl/04_modified_gravity.ipynb`).
- Beyond the training set: `Omega_k` and `T_CMB` need no training (the growth and the Poisson equation; an exact
  rescaling), `mass_split="normal" | "inverted" | "single"` and `N_eff` add corrections learnt from pairs of CLASS runs
  (`emulator/transfer/corrections.py`); all need `growth="ode"`, and agree with CLASS to better than 0.1%
  (`tutorials/emulation/05_beyond_the_training_set.ipynb`).
- Constants: `boltzemu.constants` groups every fixed number in frozen dataclasses (`PHYSICS.t_cmb`, `LIMBER.n_z`...).
- Documentation: `uv sync --extra docs && uv run mkdocs serve` (MkDocs, the API from the docstrings, the tutorials).
- Differences from CCL: the spectrum is that of `matter` ("cb" or "total") rather than a
  `p_of_k_a` argument; `Cosmology` methods take z, the functions take a.
- Angular spectra use the Limber approximation unless told otherwise, as in CCL: `bp.angular_cl(..., l_limber=100)`
  integrates the linear spectrum exactly up to that multipole (`tutorials/jaxccl/05_beyond_limber.ipynb`).
- `src/boltzemu/`: the package; `backends/` compute P(k, z) for `Cosmology`, `emulator/` holds the trained networks
  (each a self-describing folder; the published ones in `emulator/sets/default`), `jaxccl/` is the CCL port, built
  on `Cosmology` (`from boltzemu import jaxccl as ccl` reads like CCL code). `tutorials/` (notebooks: start with `00_getting_started.ipynb`; then `emulation/`, `jaxccl/` and `inference/`;
  `tutorials/README.md` says what each needs) and `tests/` are split the same way. Tests:
  `uv run --extra dev --extra class pytest` (CCL and CLASS are the references). Lint (package, tests, scripts and
  notebooks; settings in `pyproject.toml`): `uvx ruff check`.
- Emulators, as CCL has them: `Cosmology(transfer=..., matter_power_spectrum=...)` take a backend name, another trained
  family (`bp.emulator.load("my-set/transfer")`), or an emulator of P(k, z) itself, trained from arrays from any
  source (`bp.emulator.train("linear_power", inputs={...}, k=k, z=z, values=p)`); `p_of_k_a=` passes one per call.
  `bp.emulator.describe(name)` lists what an emulator covers. Names are found in the package's sets and in
  `BOLTZEMU_EMULATORS`.
- Outside an emulator's training box (parameters, or z beyond its grid) it refuses, also inside `jit`, `vmap` and
  `grad`: a `ValueError` naming the value, or a run-time error when traced. For a sampler, load it with
  `bp.emulator.load("default/transfer", outside_box="nan")` (also `"default/growth"`, or
  `PowerEmulator.with_outside_box("nan")`): only the offending points become NaN, so the sampler rejects them.
- An emulator of your own, on your box, from priors to `bp.Cosmology(..., transfer=it)`:
  `tutorials/emulation/04_train_your_own.ipynb`, or from the command line
  `uv run --extra class python tutorials/emulation/train_your_own.py --out my-emulators/linear_power`.
  `class_runs.linear_power_set` runs CLASS for many cosmologies in parallel; any other source of P(k, z) works.
- Messages (training, data generation, the command line) go through Python's `logging` under the "boltzemu" logger,
  shown with rich: `bp.set_logging("DEBUG" | "INFO" | "WARNING" | None)`, or `BOLTZEMU_LOG_LEVEL=off`;
  `bp.set_logging(rich=False)` hands them to your own logging set-up.
  `uv run boltzemu-emulator describe default` tabulates what a set covers (`--json` for the full descriptions).
- Training boltzemu's own (`--model lcdm`, `nu`, `nu_w` or `nu_w0wa`; `--set` names where they go, never the default
  set unless `--overwrite-default`): `uv run --extra class boltzemu-emulator transfer generate --model nu`, then
  `uv run boltzemu-emulator transfer train --model nu --set wide-box`; growth networks:
  `uv run boltzemu-emulator growth train --model nu --set wide-box`. The recipe: `src/boltzemu/emulator/core/priors.py`
  (box) and `config.py` (settings, overridden by a TOML file with `--config configs/nu_w0wa.toml`).
