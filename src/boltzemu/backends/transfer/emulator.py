"""Transfer function from the emulators of CLASS, at any redshift: T(k, z) = T_EH(k) exp[y_emu(k, z)].

A family of transfer emulators is a folder of models (TransferEmulators); Cosmology(transfer="emulator")
uses the shipped default set's, and any other family is passed as transfer=bp.emulator.load(...). The model is
chosen from the cosmology (core.models.choose_model: "lcdm", "nu", "nu_w" or "nu_w0wa"), or the most specific
more general one the family has. The network gives y on its (species, z, k) table; the species is
Cosmology.matter ("cb": cold dark matter and baryons; "total": all matter, the same as "cb" without massive
neutrinos), and y is interpolated linearly in ln k and in z, and multiplied by Eisenstein-Hu for the same
cosmology. With the growth factor D(z) of cold dark matter and baryons ("ode" or "pinn" backend),
P(k, z) ~ k^n_s T^2(k, z) D^2(z) reproduces CLASS's P(k, z) of that species. Pure JAX, so jit and grad apply.
Parameters must lie inside the emulator's training box (from its description), and z inside its redshift grid.
"""

from functools import cache
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from boltzemu.backends.transfer.eisenstein_hu import transfer_of_k
from boltzemu.emulator.core.models import available_model, check_lambda, guard_box
from boltzemu.emulator.core.paths import EMULATOR_WEIGHTS
from boltzemu.emulator.transfer.network import load, predict

REDSHIFT_DEPENDENT = True            # Cosmology passes z, and expects shape (n_z, *k.shape)


@cache
def _load(folder):
    with jax.ensure_compile_time_eval():          # concrete weights in the cache, even if first called under jit
        return load(Path(folder))


@cache
def emulator(model="lcdm"):
    """The default set's emulator of a model: (network, PCA arrays with the grids, description)."""
    if not (EMULATOR_WEIGHTS / model / "description.json").exists():
        raise FileNotFoundError(f"the default set has no '{model}' transfer emulator: generate its data and train "
                                f"it (boltzemu-emulator transfer generate / train --model {model})")
    return _load(str(EMULATOR_WEIGHTS / model))


def _models(folder):
    """The models of a family folder (each a sub-folder with a description), or of a single model's folder."""
    folder = Path(folder)
    if (folder / "description.json").exists():
        return {_load(str(folder))[2]["model"]: folder}
    return {path.name: path for path in sorted(folder.iterdir()) if (path / "description.json").exists()}


class TransferEmulators:
    """A family of transfer emulators (one folder per model, or one model's folder), as a Cosmology backend:
    transfer=TransferEmulators(folder), or bp.emulator.load(name). outside_box: "error" (the default) or "nan"
    (core.models.guard_box). Equal for the same folder and outside_box."""

    redshift_dependent = True

    def __init__(self, folder, outside_box="error"):
        self.folder = Path(folder).resolve()
        self.outside_box = outside_box
        self.models = _models(self.folder) if self.folder.exists() else {}

    def __eq__(self, other):
        return (isinstance(other, TransferEmulators) and other.folder == self.folder
                and other.outside_box == self.outside_box)

    def __hash__(self):
        return hash(("transfer", self.folder, self.outside_box))

    def __repr__(self):
        return f"TransferEmulators({str(self.folder)!r}, models={sorted(self.models)})"

    def model(self, name):
        if self.folder == EMULATOR_WEIGHTS.resolve():
            return emulator(name)                     # one cache for the default set
        return _load(str(self.models[name]))

    def correction(self, cosmo, k, z):
        """y_emu(k, z) for a Cosmology and its species (cosmo.matter): shape (n_z, *k.shape)."""
        name = available_model(cosmo, self.models)
        network, arrays, description = self.model(name)
        names, ranges = description["parameters"], description["ranges"]
        values = [getattr(cosmo, p) for p in names]
        grid_z, grid_k = arrays["z"], arrays["k"]
        z = jnp.atleast_1d(jnp.asarray(z, dtype=float))
        checks = [(p, value, *ranges[p]) for p, value in zip(names, values)]
        checks.append(("z", z, *np.asarray(grid_z)[[0, -1]].tolist()))          # concrete bounds, also under jit
        table = predict(description, network, arrays, jnp.stack([jnp.asarray(v, dtype=float) for v in values]))[0]
        species = description.get("species", ["cb"])
        index = species.index(cosmo.matter) if cosmo.matter in species else 0    # without neutrinos: one spectrum
        table = table.reshape(len(species), len(grid_z), len(grid_k))[index]
        k = jnp.asarray(k, dtype=float)
        in_k = jax.vmap(lambda row: jnp.interp(jnp.log(k.ravel()), jnp.log(grid_k), row))(table)   # (n_grid_z, n_k)
        in_kz = jax.vmap(lambda column: jnp.interp(z, grid_z, column), in_axes=1, out_axes=1)(in_k)  # (n_z, n_k)
        result = check_lambda(cosmo, name, in_kz.reshape((len(z),) + k.shape))
        return guard_box(result, checks, self.outside_box)

    def __call__(self, cosmo, k, z=0.0):
        return transfer_of_k(jnp.asarray(k, dtype=float), cosmo.omega_cdm, cosmo.omega_b) * jnp.exp(
            self.correction(cosmo, k, z))


DEFAULT = TransferEmulators(EMULATOR_WEIGHTS)


def correction(cosmo, k, z):
    """y_emu(k, z) of the default set."""
    return DEFAULT.correction(cosmo, k, z)


def transfer(cosmo, k, z=0.0):
    """T(k, z) from the default set (Cosmology's transfer="emulator")."""
    return DEFAULT(cosmo, k, z)


def clear_cache():
    """Forget loaded emulators (after retraining one)."""
    _load.cache_clear()
    emulator.cache_clear()
