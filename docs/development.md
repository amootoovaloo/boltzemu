# Development

```bash
uv sync --extra dev --extra class
uv run pytest -n 8                       # the whole suite in parallel, about 3 minutes (CCL and CLASS are the references)
uv run pytest -n 8 -m "not slow"         # the quick tests, under a minute
uvx ruff check                           # lint: the package, tests, scripts and notebooks
uv run mkdocs serve                      # this site (the docs extra)
```

Every extra, with its pip equivalent, is listed in [Installation](installation.md).

- **Layout.** `src/boltzemu/`: `backends/` compute $P(k, z)$ for `Cosmology`, `emulator/` holds the networks and
  their training, `jaxccl/` is the CCL port. `tests/` mirrors it (`tests/backends`, `tests/emulator`,
  `tests/jaxccl`); `tests/test_ccl_examples.py` runs CCL's example notebooks again and checks that their agreement
  with CCL holds.
- **Constants.** Every fixed number is in `boltzemu.constants`, one module per topic, grouped in frozen dataclasses
  (`PHYSICS`, `LIMBER`, `HALOS`...), each attribute described in its docstring. The scripts' settings are there too
  (`boltzemu.constants.scripts`).
- **Shared helpers.** CCL's array shapes are in `boltzemu.shapes`, compiling once in `boltzemu.compiled`.
- **Docstrings** follow the Google style (`Args:`, `Returns:`, `Attributes:`), which the API reference renders.
- **Tests** compare with a reference at a tolerance in relative terms (`atol=0`): a default absolute tolerance can
  hide large errors in small numbers.
- **Slow tests** (5 s or more: comparisons with CLASS and CCL, derivative checks, training) carry `@pytest.mark.slow`.
  Continuous integration runs lint, the quick tests and the strict documentation build on every push and pull request,
  and the whole suite every night (`.github/workflows/ci.yml`); every tutorial runs once a week
  (`.github/workflows/notebooks.yml`). Every Monday, boltzemu also meets the newest pyccl
  (`.github/workflows/ccl-upstream.yml`): the audit of its names and signatures, and CCL's own tests and benchmarks,
  which must pass at least as often as `scripts/ccl_suite_baseline.json` records. Tests that need the CLASS training
  sets in `data/` skip without them.
