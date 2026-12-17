"""Transfer function from the emulators of CLASS, at any redshift: T(k, z) = T_EH(k) exp[y_emu(k, z)].

The emulator is chosen from the cosmology (boltzemu.models.choose_model: "lcdm", "nu", "nu_w" or
"nu_w0wa"). The network gives y on its (species, z, k) table; the species is Cosmology.matter ("cb":
cold dark matter and baryons; "total": all matter, the same as "cb" without massive neutrinos), and y
is interpolated linearly in ln k and in z, and multiplied by Eisenstein-Hu for the same cosmology. With
the growth factor D(z) of cold dark matter and baryons ("ode" or "pinn" backend), P(k, z) ~ k^n_s
T^2(k, z) D^2(z) reproduces CLASS's P(k, z) of that species. Pure JAX, so jit and grad apply.
Parameters must lie inside the emulator's training box, and z inside its redshift grid (0 to 10).
"""

from functools import cache

import jax
import jax.numpy as jnp

from boltzemu.emulation.transfer.network import load, predict
from boltzemu.models import check_lambda, choose_model, concrete
from boltzemu.paths import EMULATOR_WEIGHTS
from boltzemu.priors import EMULATOR_MODELS, EMULATOR_RANGES, check_range
from boltzemu.transfer.eisenstein_hu import transfer_of_k

REDSHIFT_DEPENDENT = True            # Cosmology passes z, and expects shape (n_z, *k.shape)


@cache
def emulator(model="lcdm"):
    if not (EMULATOR_WEIGHTS / model / "settings.json").exists():
        raise FileNotFoundError(f"the '{model}' emulator is not trained yet: run scripts/generate_class_data.py "
                                f"--model {model} and scripts/train_emulator.py --model {model}")
    with jax.ensure_compile_time_eval():          # concrete weights in the cache, even if first called under jit
        return load(model)


def correction(cosmo, k, z, model=None):
    """y_emu(k, z) for a Cosmology and its species (cosmo.matter): shape (n_z, *k.shape)."""
    model = choose_model(cosmo) if model is None else model
    network, arrays, settings = emulator(model)
    names = EMULATOR_MODELS[model]
    values = [getattr(cosmo, p) for p in names]
    for name, value in zip(names, values):
        if concrete(value):                                         # values are unknown inside jit
            check_range(name, value, EMULATOR_RANGES[name])
    grid_z, grid_k = arrays["z"], arrays["k"]
    z = jnp.atleast_1d(jnp.asarray(z, dtype=float))
    if concrete(z) and (float(z.min()) < float(grid_z[0]) or float(z.max()) > float(grid_z[-1])):
        raise ValueError(f"the '{model}' emulator covers {float(grid_z[0]):g} <= z <= {float(grid_z[-1]):g}")
    table = predict(model, network, arrays, jnp.stack([jnp.asarray(v, dtype=float) for v in values]))[0]
    species = settings.get("species", ["cb"])
    index = species.index(cosmo.matter) if cosmo.matter in species else 0    # without neutrinos: one spectrum
    table = table.reshape(len(species), len(grid_z), len(grid_k))[index]
    k = jnp.asarray(k, dtype=float)
    in_k = jax.vmap(lambda row: jnp.interp(jnp.log(k.ravel()), jnp.log(grid_k), row))(table)   # (n_grid_z, n_k)
    in_kz = jax.vmap(lambda column: jnp.interp(z, grid_z, column), in_axes=1, out_axes=1)(in_k)  # (n_z, n_k)
    return check_lambda(cosmo, model, in_kz.reshape((len(z),) + k.shape))


def transfer(cosmo, k, z=0.0):
    return transfer_of_k(jnp.asarray(k, dtype=float), cosmo.omega_cdm, cosmo.omega_b) * jnp.exp(correction(cosmo, k, z))
