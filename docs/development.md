# Development

```bash
uv sync --extra dev --extra class
uv run pytest                            # CCL and CLASS are the references
uvx ruff check                           # lint: the package, tests, scripts and notebooks
uv run mkdocs serve                      # this site (uv sync --extra docs)
```

- **Layout.** `src/boltzemu/`: `backends/` compute $P(k, z)$ for `Cosmology`, `emulator/` holds the networks and
  their training, `jaxccl/` is the CCL port. `tests/` and `tutorials/` are split the same way.
- **Constants.** Every fixed number is in `boltzemu.constants`, grouped in frozen dataclasses (`PHYSICS`, `LIMBER`,
  `HALOS`...), each attribute described in its docstring.
- **Docstrings** follow the Google style (`Args:`, `Returns:`, `Attributes:`), which the API reference renders.
- **Tests** compare with a reference at a tolerance in relative terms (`atol=0`): a default absolute tolerance can
  hide large errors in small numbers.
