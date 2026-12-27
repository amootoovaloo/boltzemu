# Coming from CCL

boltzemu has CCL's names, signatures, units and defaults, so a CCL script runs with one line changed:

```python
import pyccl as ccl                  # before
from boltzemu import jaxccl as ccl   # after
```

Everything else reads the same: `ccl.Cosmology(...)`, `ccl.comoving_radial_distance(cosmo, a)`,
`ccl.linear_matter_power(cosmo, k, a)`, `ccl.WeakLensingTracer(...)`, `ccl.angular_cl(...)`, `ccl.correlation(...)`,
`ccl.halos`, `ccl.nl_pt`, `ccl.Pk2D`, `ccl.CosmologyCalculator`. CCL's own example notebooks run this way, side by
side with CCL, in [CCL's examples](../tutorials/ccl_examples/01_distances.ipynb).

## What changes

<div class="bz-nowrap" markdown>

| | In CCL | In boltzemu |
|---|---|---|
| Linear spectrum | `"boltzmann_camb"`, `"boltzmann_class"`, the fits | `"emulator"`, the default; `"boltzmann_class"` gives it too |
| HMcode-2020 | `matter_power_spectrum="camb"` | `"hmcode2020"`, CCL's keys under `"hmcode2020"` |
| Parameters | any value | inside the emulators' training box |
| Neutrino temperature | `T_ncdm` = 0.71611 | `T_ncdm` = 0.71637, from $N_\mathrm{eff} = 3.044$ |
| Speed | every call | compiled once with `jax.jit`, then milliseconds |
| Derivatives | finite differences | exact, with `jax.grad` and `jax.jacfwd` |

</div>

**The linear spectrum** comes from the emulators of CLASS, so no Boltzmann code runs. `transfer_function="emulator"`
is the default, and CCL's `"boltzmann_class"` means the same. `"boltzmann_camb"` and `"boltzmann_isitgr"` are refused
with a message that says so; CCL's fits (`"eisenstein_hu"`, `"eisenstein_hu_nowiggles"`, `"bbks"`) are all there.

**HMcode-2020** is computed in JAX rather than by CAMB. Ask for it with `matter_power_spectrum="hmcode2020"`, and
put CCL's keys under `"hmcode2020"` in place of `"camb"`:

```python
cosmo = ccl.Cosmology(
    Omega_c=0.27,
    Omega_b=0.045,
    h=0.67,
    n_s=0.96,
    sigma8=0.8,
    matter_power_spectrum="hmcode2020",
    extra_parameters={
        "hmcode2020": {
            "halofit_version": "mead2020_feedback",
            "HMCode_logT_AGN": 7.8,
        }
    },
)
```

**The training box.** The emulators cover a box of parameters (the [emulators' boxes](class-and-ccl.md)). A
cosmology outside it is refused with its range, rather than extrapolated. A sampler can ask for NaN there instead
(`bp.emulator.load(..., outside_box="nan")`), and a box of your own takes an emulator of your own
([build your own set](../tutorials/emulation/03_train_your_own.ipynb)).

**The neutrino temperature** is the one the emulators were trained with: three species sharing
$N_\mathrm{eff} = 3.044$. CCL's default differs by 0.04%, which moves $P(k)$ by about 0.07% with three massive
species. `bp.to_ccl(cosmo)` passes boltzemu's to CCL, so that the two codes describe the same universe.

**Massive neutrinos and galaxies.** As in CCL, every spectrum is that of all matter by default. With
`matter="cb"`, the halo model and galaxy clustering use cold dark matter and baryons, which galaxies trace below
the neutrinos' free-streaming length; lensing always uses all matter.

## Speed: compile once

A CCL script runs as it is, and boltzemu compiles each of its pieces on first use. For many evaluations, write the
computation as a function of the parameters and compile it once with `jax.jit`; it then takes milliseconds for any
parameter values ([compiling and speed](speed.md)):

```python
import jax
import numpy as np

k = np.geomspace(1e-4, 1, 200)


@jax.jit
def power(omega_c, sigma8):
    cosmo = ccl.Cosmology(
        Omega_c=omega_c, Omega_b=0.045, h=0.67, n_s=0.96, sigma8=sigma8
    )
    return ccl.nonlin_matter_power(cosmo, k, 1.0)


power(0.27, 0.8)  # compiles: about a second
power(0.26, 0.81)  # then a few milliseconds
gradient = jax.jacfwd(power, argnums=(0, 1))(0.27, 0.8)  # exact derivatives
```

Inside a compiled function, keep the redshifts of each tracer's $n(z)$ fixed and pass the values of $n(z)$ as
arguments ([tracers inside a compiled function](speed.md#tracers-inside-jit)).

## Going further

- [Differences from CCL](differences.md): where boltzemu departs from CCL, and why.
- [CLASS, emulators and CCL](class-and-ccl.md): the same universe in the three codes.
- [Using pyccl](../api/pyccl_bridge.md): `bp.to_ccl(cosmo)`, the same cosmology in pyccl itself.
