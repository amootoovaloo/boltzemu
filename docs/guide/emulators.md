# Emulators

## Sets

An emulator set is configured, built and used as a whole. Its configuration, one TOML file, holds only what you
choose: the prior of every input, the models, and the grids of the CLASS runs. From it, one command makes everything
the set needs:

- the **base emulators** of CLASS's transfer function, one per model (`lcdm`, `nu`, `nu_w`, `nu_w0wa`), for three
  equal neutrino masses, $N_\mathrm{eff} = 3.044$ and the default neutrino temperature;
- **every correction** those models need, on the same box: $N_\mathrm{eff}$ without massive neutrinos for `lcdm`;
  for the others, $N_\mathrm{eff}$ with the neutrinos' temperature `T_ncdm`, the normal and inverted hierarchies,
  one massive species, and any list of two or three masses. The corrections are never chosen: a set always has all
  of them, so whatever its box, it carries the same physics.

```bash
uv run --extra class boltzemu-emulator set build --config my-set.toml     # resumes where it stopped
uv run boltzemu-emulator set status --config my-set.toml                  # what is built and what is left
```

```toml
name = "wide"

[priors]                  # each prior is widened by 10% of its width into the training box
omega_cdm = [0.08, 0.16]
m_nu = [0.06, 1.0]

[models.nu]
sizes = [4096, 512, 512]  # CLASS runs: training, validation, test
```

Values not given keep those of the shipped set, `src/boltzemu/emulator/configs/default.toml`.

The build stores its CLASS runs in `data/sets/<name>/`, as $\ln T(k, z)$ itself, each file labelled with a hash of
the recipe it was made with, so that a build resumes safely and two sets never overwrite each other. The growth that
the emulators' bookkeeping removes from $\ln T$ is applied when training, never stored: CCL's growth, the only one
boltzemu has. The build ends with a **final check**: fresh CLASS runs of the full linear spectrum, base emulator and
corrections together, inside the prior, for every model and for combinations of the hierarchies and lists of masses
with $N_\mathrm{eff}$, `T_ncdm` and dark energy. Its largest error is written into the set's manifest, `set.json`,
with the configuration, every component's box and test error, the conventions and the provenance.

## Using a set

```python
cosmo = bp.Cosmology(..., transfer_function=bp.emulator.load("wide/transfer"))
```

A set is used as a whole: the corrections come from the same set as the base emulators, never from another. When it
is loaded, every component is checked against today's conventions (the physical constants, the growth and the
settings of the growth equation); a set built with other conventions is refused. Outside its training box a
set raises an error, also inside `jit`; load it with `outside_box="nan"` to get NaN instead, for a sampler. A folder
without a manifest is refused: build a set.

The shipped set, `default`, is one such set, built from `default.toml`, with the four models and all their
corrections:

```bash
uv run boltzemu-emulator describe default        # what each component covers, and its test error
```

The CLASS settings, the boxes, and the same universe in CCL are in [CLASS, the emulators and CCL](class-and-ccl.md).

## Emulators of $P(k, z)$ itself

An emulator of the linear or nonlinear spectrum, from arrays of any source (CLASS, another code, simulations):

```python
emulator = bp.emulator.train("linear_power", inputs={"omega_cdm": ..., "h": ...}, k=k, z=z, values=p,
                             physics={"mass_split": "normal"})
emulator.save("my-emulators/plin")
cosmo = bp.Cosmology(..., transfer_function=bp.emulator.load("my-emulators/plin"))
```

Corrections cannot apply to it, as it emulates the whole spectrum. Instead it records the physics of its runs for
what is not one of its inputs (`physics=`: the neutrino split, `Neff`, `T_ncdm`, `T_CMB`; boltzemu's defaults unless
given), and refuses a cosmology with other physics. See the tutorial
[train your own](../tutorials/emulation/03_train_your_own.ipynb).

`bp.emulator.load(name)` looks a name up in the package's own sets, then in the folders listed in the environment
variable `BOLTZEMU_EMULATORS`; a path works too.
