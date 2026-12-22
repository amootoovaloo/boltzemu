# Emulators

## The shipped set

`src/boltzemu/emulator/sets/default` holds, for each model (`lcdm`, `nu`, `nu_w`, `nu_w0wa`), an emulator of
CLASS's transfer function and a growth network, and the corrections for hierarchies and $N_\mathrm{eff}$. Each is a
folder with its network and a `description.json`: its inputs, its training box and the conventions it assumes.

```bash
uv run boltzemu-emulator describe default        # what each emulator covers
```

The CLASS settings they were trained with, their boxes, and the same universe in CCL are in
[CLASS, the emulators and CCL](class-and-ccl.md).

The model is chosen from the cosmology. Outside an emulator's training box it refuses, also inside `jit`: load it
with `outside_box="nan"` to get NaN instead, for a sampler.

```python
cosmo = bp.Cosmology(..., transfer_function=bp.emulator.load("default/transfer", outside_box="nan"))
```

## Your own

An emulator of $P(k, z)$ from arrays, from any source (CLASS, another code, simulations):

```python
emulator = bp.emulator.train("linear_power", inputs={"omega_cdm": ..., "h": ...}, k=k, z=z, values=p)
emulator.save("my-emulators/plin")
cosmo = bp.Cosmology(..., transfer_function=bp.emulator.load("my-emulators/plin"))
```

See the tutorial [train your own](../tutorials/emulation/04_train_your_own.ipynb), or the script
`tutorials/emulation/train_your_own.py`.

`bp.emulator.load(name)` looks a name up in the package's own sets, then in the folders listed in the environment
variable `BOLTZEMU_EMULATORS`; a path works too. `bp.emulator.describe(name)` lists what an emulator covers.

## Retraining boltzemu's own

```bash
uv run --extra class boltzemu-emulator transfer generate --model nu
uv run boltzemu-emulator transfer train --model nu --set wide-box
uv run boltzemu-emulator growth train --model nu --set wide-box
uv run --extra class boltzemu-emulator correction generate --name normal
uv run boltzemu-emulator correction train --name normal --set wide-box
```

The box is `src/boltzemu/emulator/core/priors.py`, the settings `config.py` (overridden by `--config` with a TOML
file). The shipped set is never overwritten unless `--overwrite-default`.
