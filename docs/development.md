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
  their training, `jaxccl/` is the CCL port. `tests/` and `tutorials/` are split the same way.
- **Constants.** Every fixed number is in `boltzemu.constants`, grouped in frozen dataclasses (`PHYSICS`, `LIMBER`,
  `HALOS`...), each attribute described in its docstring.
- **Docstrings** follow the Google style (`Args:`, `Returns:`, `Attributes:`), which the API reference renders.
- **Tests** compare with a reference at a tolerance in relative terms (`atol=0`): a default absolute tolerance can
  hide large errors in small numbers.
- **Slow tests** (5 s or more: comparisons with CLASS and CCL, derivative checks, training) carry
  `@pytest.mark.slow`. Continuous integration runs lint, the quick tests and the strict documentation build on every
  push and pull request, and the whole suite every night (`.github/workflows/ci.yml`). Tests that need the CLASS
  training sets in `data/` skip without them.
