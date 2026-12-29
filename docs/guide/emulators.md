# Emulators

The emulators reproduce CLASS's transfer function, run with the settings below, on a box of parameters for each
model. They come in sets: the shipped set, `default`, and any set you build.

## The CLASS runs

<div class="bz-nowrap" markdown>

| | CLASS setting of the training runs |
|---|---|
| Version, precision | classy 3.4.5, CLASS's default precision |
| Spectrum | `output="mPk"`, `P_k_max_1/Mpc=60`, `z_max_pk=10` |
| Densities, Hubble | `omega_cdm`, `omega_b`, `h` |
| Primordial spectrum | `A_s` $= 2.1 \times 10^{-9}$, `n_s` $= 0.965$ |
| Massive neutrinos | `N_ncdm=3`, `m_ncdm` $= \sum m_\nu / 3$ each, `T_ncdm` $= 0.71637$ |
| Light species | `N_ur` $= N_\mathrm{rel}$ (below), with $N_\mathrm{eff} = 3.044$ (none left) |
| CMB temperature | `T_cmb` $= 2.7255$ K |
| Dark energy | `Omega_Lambda=0`, `w0_fld`, `wa_fld` |
| Spectra kept | all matter, and cold dark matter with baryons (`cdmbar=True`) |

</div>

The amplitude and $n_s$ are fixed in the training runs because the emulators learn the transfer function, which
depends on neither: boltzemu multiplies it by the primordial spectrum of the cosmology at hand. Curvature and
$T_\mathrm{CMB}$ need no emulator of their own ([how extensions work](cosmology.md#how-extensions-work)).

## The training boxes

The model is chosen from the cosmology. Outside its box an emulator refuses with the range, also inside `jit`;
loaded with `outside_box="nan"`, it gives NaN there instead, for a sampler. A box of your own takes a set of your
own ([sets](#sets)).

<div class="bz-nowrap" markdown>

| Model | Used when | Parameters and ranges |
|---|---|---|
| `lcdm` | $\sum m_\nu = 0$, $w_0 = -1$, $w_a = 0$ | <ul><li>$\omega_c \in [0.096, 0.144]$</li><li>$\omega_b \in [0.0195, 0.0255]$</li><li>$h \in [0.58, 0.82]$</li></ul> |
| `nu` | $\sum m_\nu > 0$, $w_0 = -1$, $w_a = 0$ | <ul><li>those of `lcdm`</li><li>$\sum m_\nu \in [0.016, 0.544]$ eV</li></ul> |
| `nu_w` | $w_a = 0$ | <ul><li>those of `nu`</li><li>$w_0 \in [-1.36, -0.64]$</li></ul> |
| `nu_w0wa` | otherwise | <ul><li>those of `nu_w`</li><li>$w_a \in [-1.68, 0.48]$</li></ul> |

</div>

<div class="bz-nowrap" markdown>

| Correction | Used when | Range |
|---|---|---|
| `normal`, `inverted` | `mass_split="normal"` (default), `"inverted"` | <ul><li>$\sum m_\nu \ge 0.0593$ eV (normal)</li><li>$\sum m_\nu \ge 0.0995$ eV (inverted)</li></ul> |
| `single` | `mass_split="single"` (one massive species) | <ul><li>those of `nu`</li></ul> |
| `masses`, `two_masses` | a list of three, or two, masses | <ul><li>those of `nu`</li><li>any shares of the sum</li></ul> |
| `neff` | $N_\mathrm{eff} \ne 3.044$, no massive neutrinos | <ul><li>$N_\mathrm{eff} \in [1.75, 4.75]$</li></ul> |
| `neff_nu` | other $N_\mathrm{eff}$ or `T_ncdm`, three massive species | <ul><li>$N_\mathrm{rel} \in [0, 2.21]$</li><li>`T_ncdm` $\in [0.685, 0.745]$</li></ul> |
| `neff_single` | the same, one massive species | <ul><li>$N_\mathrm{rel} \in [0.56, 3.90]$</li><li>`T_ncdm` as `neff_nu`</li></ul> |
| `neff_two_masses` | the same, a list of two masses | <ul><li>$N_\mathrm{rel} \in [0, 3.05]$</li><li>any share of the sum</li></ul> |

</div>

$N_\mathrm{rel}$ is the number of massless species, with $N_\mathrm{ncdm}$ massive ones (three, one or two):

$$
N_\mathrm{rel} = N_\mathrm{eff} - N_\mathrm{ncdm} \left(\frac{T_\mathrm{ncdm}}{T_0}\right)^4 .
$$

Dark energy other than $\Lambda$ comes with massive neutrinos only. The command line lists the same, from each
emulator's `description.json`:

```bash
uv run boltzemu-emulator describe default
```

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
# resumes where it stopped
uv run --extra class boltzemu-emulator set build --config my-set.toml
# what is built and what is left
uv run boltzemu-emulator set status --config my-set.toml
```

```toml
name = "wide"

# each prior is widened by 10% of its width into the training box
[priors]
omega_cdm = [0.08, 0.16]
m_nu = [0.06, 1.0]

[models.nu]
# CLASS runs: training, validation, test
sizes = [4096, 512, 512]
```

Values not given keep those of the default set, `src/boltzemu/emulator/configs/narrowprior.toml`.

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
settings of the growth equation); a set built with other conventions is refused, as is a folder without a manifest.

The default set, `narrowprior`, is one such set, built from `narrowprior.toml`, with the four models and all their
corrections:

```bash
# what each component covers, and its test error
uv run boltzemu-emulator describe default
```

## Emulating $P(k, z)$

An emulator of the linear or nonlinear spectrum, from arrays of any source (CLASS, another code, simulations):

```python
emulator = bp.emulator.train(
    "linear_power", inputs={"omega_cdm": ..., "h": ...}, k=k, z=z, values=p,
    physics={"mass_split": "normal"},
)
emulator.save("my-emulators/plin")
cosmo = bp.Cosmology(
    ..., transfer_function=bp.emulator.load("my-emulators/plin")
)
```

Corrections cannot apply to it, as it emulates the whole spectrum. Instead it records the physics of its runs for
what is not one of its inputs (`physics=`: the neutrino split, `Neff`, `T_ncdm`, `T_CMB`; boltzemu's defaults unless
given), and refuses a cosmology with other physics. See the tutorial
[train your own](../tutorials/emulation/03_train_your_own.ipynb).

`bp.emulator.load(name)` looks a name up in the package's own sets, then in the folders listed in the environment
variable `BOLTZEMU_EMULATORS`; a path works too.
