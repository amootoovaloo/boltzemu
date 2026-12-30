"""Transfer function from the emulators of CLASS, at any redshift: T(k, z) = T_EH(k) exp[y_emu(k, z)].

A family of transfer emulators is a folder of models (TransferEmulators); Cosmology(transfer_function="emulator")
uses the shipped default set's, and any other family is passed as transfer_function=bp.emulator.load(...). The model is
chosen from the cosmology (core.models.choose_model: "lcdm", "nu", "nu_w" or "nu_w0wa"), or the most specific
more general one the family has. The network gives y on its (species, z, k) table; the species is
Cosmology.matter ("cb": cold dark matter and baryons; "total": all matter, the same as "cb" without massive
neutrinos), and y is interpolated linearly in ln k and in z, and multiplied by Eisenstein-Hu for the same
cosmology. With the growth factor D(z) of cold dark matter and baryons (the growth equation),
P(k, z) ~ k^n_s T^2(k, z) D^2(z) reproduces CLASS's P(k, z) of that species. Pure JAX, so jit and grad apply.
Parameters must lie inside the emulator's training box (from its description), and z inside its redshift grid.

Beyond what the emulators were trained on (equal neutrino masses, N_eff = 3.044, T_CMB = 2.7255 K):

* a hierarchy, one massive species, a list of masses, N_eff and T_ncdm add the corrections of the same set to y
  (built with it, emulator.build);
* T_CMB = t x 2.7255 K is a rescaling: the physics of the early universe depends on the densities at a given
  temperature, so T(k, z) equals that of the reference temperature at omega / t^3 (omega_cdm, omega_b), k / t and
  1 + z' = t (1 + z), with h such that the dark energy is unchanged (exact to 0.02% against CLASS);
* curvature changes the growth, which the growth backend computes, and multiplies T by 1 - 3 K / k^2 (Cosmology;
  0.02% against CLASS for |Omega_k| <= 0.05 and k > 0.01 1/Mpc).
"""

from functools import cache
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from boltzemu.backends.transfer.eisenstein_hu import transfer_of_k
from boltzemu.background import massless_species
from boltzemu.constants import PHYSICS
from boltzemu.emulator.core.models import available_model, check_lambda, guard_box
from boltzemu.emulator.core.paths import EMULATOR_WEIGHTS
from boltzemu.emulator.core.setconfig import MASSIVE_SPECIES
from boltzemu.emulator.transfer.network import load, load_correction, predict
from boltzemu.neutrinos import mass_shares


@cache
def _load(folder):
    with jax.ensure_compile_time_eval():  # concrete weights in the cache, even if first called under jit
        return load(Path(folder))


@cache
def emulator(model="lcdm"):
    """The default set's emulator of a model: (network, PCA arrays with the grids, description)."""
    if not (EMULATOR_WEIGHTS / model / "description.json").exists():
        raise FileNotFoundError(
            f"the default set has no '{model}' transfer emulator: build the set (boltzemu-emulator set build)"
        )
    return _load(str(EMULATOR_WEIGHTS / model))


@cache
def _correction(set_folder, name):
    """A correction of a set, from that set's own folder: a set is used as a whole, never mixed with another."""
    folder = Path(set_folder) / "corrections" / name
    if not (folder / "description.json").exists():
        raise FileNotFoundError(
            f"the set in {set_folder} has no '{name}' correction, which this cosmology needs: "
            "build the set with boltzemu-emulator set build, which makes every correction"
        )
    with jax.ensure_compile_time_eval():
        return load_correction(folder)


def _known(value, default):
    """True if the value is known to be the default (a traced value is not known)."""
    return not isinstance(value, jax.core.Tracer) and float(value) == default


def reference(cosmo):
    """The temperature ratio t = T_CMB / 2.7255 K and the parameters at the reference temperature (module
    docstring): omega_cdm, omega_b and h."""
    if _known(cosmo.T_CMB, PHYSICS.t_cmb):
        return 1.0, cosmo.omega_cdm, cosmo.omega_b, cosmo.h
    t = cosmo.T_CMB / PHYSICS.t_cmb
    omega_cdm, omega_b = cosmo.omega_cdm / t**3, cosmo.omega_b / t**3
    h = jnp.sqrt(cosmo.h**2 + (omega_cdm + omega_b) - (cosmo.omega_cdm + cosmo.omega_b))
    return t, omega_cdm, omega_b, h


def _on_grid(table, grid_k, grid_z, k, z):
    """A (n_grid_z, n_grid_k) table, linear in ln k and in z, at k (any shape) and z (n_z,): (n_z, k.size)."""
    in_k = jax.vmap(lambda row: jnp.interp(jnp.log(k.ravel()), jnp.log(grid_k), row))(table)
    return jax.vmap(lambda column: jnp.interp(z, grid_z, column), in_axes=1, out_axes=1)(in_k)


def _models(folder):
    """The models of a family folder (each a sub-folder with a description), or of a single model's folder."""
    folder = Path(folder)
    if (folder / "description.json").exists():
        return {_load(str(folder))[2]["model"]: folder}
    return {path.name: path for path in sorted(folder.iterdir()) if (path / "description.json").exists()}


class TransferEmulators:
    r"""A family of transfer emulators, one folder per model or one model's folder, as a `Cosmology` backend:
    `transfer_function=TransferEmulators(folder)`, or `transfer_function=bp.emulator.load(name)`.

    Called as `emulators(k, a, cosmo)`, as CCL's spectra, it gives the transfer function $T(k, a)$: shaped like `k`
    for a number `a`, (n_a, *k.shape) for an array. Two
    families are equal for the same folder and `outside_box`.

    Args:
        folder: The family's folder.
        outside_box: What a cosmology outside the training box gives: `"error"` (the default, also inside `jit`)
            or `"nan"`, for samplers (`core.models.guard_box`).
    """

    def __init__(self, folder, outside_box="error"):
        self.folder = Path(folder).resolve()
        self.outside_box = outside_box
        self.models = _models(self.folder) if self.folder.exists() else {}
        self.set_folder = self.folder.parent  # the set the family belongs to: its corrections too
        if self.folder.exists() and not (self.set_folder / "set.json").exists():
            raise FileNotFoundError(
                f"{self.folder} is not part of an emulator set ({self.set_folder / 'set.json'} is "
                "missing): sets are built as a whole, boltzemu-emulator set build --config <file>"
            )

    def __eq__(self, other):
        return (
            isinstance(other, TransferEmulators)
            and other.folder == self.folder
            and other.outside_box == self.outside_box
        )

    def __hash__(self):
        return hash(("transfer", self.folder, self.outside_box))

    def __repr__(self):
        return f"TransferEmulators({str(self.folder)!r}, models={sorted(self.models)})"

    def model(self, name):
        if self.folder == EMULATOR_WEIGHTS.resolve():
            return emulator(name)  # one cache for the default set
        return _load(str(self.models[name]))

    def correction(self, cosmo, k, z):
        r"""The emulated

        $$
        y(k, z) = \ln\frac{T(k, z)}{T_\mathrm{EH}(k)} - \ln\frac{D(z)}{D(0)}
        $$

        of a `Cosmology` and its spectrum
        (`cosmo.matter`), at the wavenumbers and redshifts of the reference temperature (module docstring), the
        corrections included: shape (n_z, *k.shape)."""
        name = available_model(cosmo, self.models)
        network, arrays, description = self.model(name)
        t, omega_cdm, omega_b, h = reference(cosmo)
        fields = self._inputs(cosmo, omega_cdm, omega_b, h)
        if cosmo.mass_split == "list":  # the inputs of the general correction
            fields["lightest_share"], fields["middle_share"] = mass_shares(cosmo.masses)
        k = jnp.asarray(k, dtype=float) / t
        z = jnp.atleast_1d(jnp.asarray(z, dtype=float))
        if not (isinstance(t, float) and t == 1.0):
            z = jnp.maximum(t * (1 + z) - 1, 0.0)  # at z = 0 a colder universe is not yet "today"
        grid_z, grid_k = arrays["z"], arrays["k"]
        checks = [("z", z, *np.asarray(grid_z)[[0, -1]].tolist())]  # concrete bounds, also under jit
        y = self._table(description, network, arrays, fields, cosmo.matter, checks)
        result = _on_grid(y, grid_k, grid_z, k, z)
        for correction in self.corrections(cosmo):
            net, grids, info = _correction(str(self.set_folder), correction)
            # N_rel, the massless species, of the correction's own number of massive species (three for neff_nu,
            # whatever the split: the correction is learnt with three equal masses)
            own = dict(fields, N_rel=massless_species(cosmo.Neff, MASSIVE_SPECIES.get(correction, 3), cosmo.T_ncdm))
            delta = self._table(info, net, grids, own, cosmo.matter, checks)
            if correction in ("neff", "neff_nu"):  # exactly zero at the reference values
                standard = dict(
                    fields,
                    Neff=PHYSICS.n_eff,
                    T_ncdm=PHYSICS.neutrino_temperature_ratio,
                    N_rel=massless_species(PHYSICS.n_eff, 3, PHYSICS.neutrino_temperature_ratio),
                )
                delta = delta - self._table(info, net, grids, standard, cosmo.matter, [])
            result = result + _on_grid(delta, grids["k"], grids["z"], k, z)
        result = check_lambda(cosmo, name, result.reshape((len(z),) + k.shape))
        return guard_box(result, checks, self.outside_box)

    @staticmethod
    def _inputs(cosmo, omega_cdm, omega_b, h):
        """The inputs of the networks, by name."""
        return {
            "omega_cdm": omega_cdm,
            "omega_b": omega_b,
            "h": h,
            "m_nu": cosmo.m_nu,
            "w0": cosmo.w0,
            "wa": cosmo.wa,
            "Neff": cosmo.Neff,
            "T_ncdm": cosmo.T_ncdm,
        }

    def check(self, cosmo, z):
        """The errors of `correction` for a cosmology of known values at the reference temperature, without computing
        the spectrum: what to call before a compiled function, in which the values are unknown."""
        name = available_model(cosmo, self.models)
        fields = self._inputs(cosmo, cosmo.omega_cdm, cosmo.omega_b, cosmo.h)
        checks, last = [], None
        for folder in (None, *self.corrections(cosmo)):
            _, arrays, info = self.model(name) if folder is None else _correction(str(self.set_folder), folder)
            checks += [(p, fields[p], *info["ranges"][p]) for p in info["parameters"] if p in fields]
            last = arrays["z"] if folder is None else last
        checks.append(("z", z, *np.asarray(last)[[0, -1]].tolist()))
        guard_box(jnp.zeros(()), checks, self.outside_box)

    def corrections(self, cosmo):
        r"""The corrections a `Cosmology` needs: its neutrino split or list of masses, and $N_\mathrm{eff}$.

        In a set built by `emulator.build`, $N_\mathrm{eff}$ comes with the massive neutrinos' temperature.
        """
        split = cosmo.mass_split in ("normal", "inverted", "single") and cosmo.n_massive_nu
        needed = [cosmo.mass_split] if split else []
        if cosmo.mass_split == "list":  # any list: a general correction
            needed = ["two_masses" if cosmo.n_massive_nu == 2 else "masses"]
        standard_neff = _known(cosmo.Neff, PHYSICS.n_eff)
        if cosmo.n_massive_nu:
            if not (standard_neff and _known(cosmo.T_ncdm, PHYSICS.neutrino_temperature_ratio)):
                # one or two massive species with N_eff or T_ncdm: one joint correction where the set has it (sets
                # built before them add the split's and N_eff's)
                joint = {"single": "neff_single", "two_masses": "neff_two_masses"}.get(needed[0] if needed else "")
                if joint and (self.set_folder / "corrections" / joint).exists():
                    needed = [joint]
                else:
                    needed.append("neff_nu")
        elif not standard_neff:
            needed.append("neff")
        return needed

    @staticmethod
    def _table(description, network, arrays, fields, matter, checks):
        """The emulated (n_grid_z, n_grid_k) table of a species; appends the box checks of its inputs to checks."""
        names, ranges = description["parameters"], description["ranges"]
        values = [fields[p] for p in names]
        checks.extend((p, value, *ranges[p]) for p, value in zip(names, values))
        flat = predict(description, network, arrays, jnp.stack([jnp.asarray(v, dtype=float) for v in values]))[0]
        species = description.get("species", ["cb"])
        index = species.index(matter) if matter in species else 0  # without neutrinos: one spectrum
        return flat.reshape(len(species), len(arrays["z"]), len(arrays["k"]))[index]

    def __call__(self, k, a, cosmo):
        r"""$T(k, a)$ as a `transfer_function=` backend, with CCL's shapes."""
        values = self._at_redshifts(cosmo, k, 1 / jnp.atleast_1d(jnp.asarray(a, dtype=float)) - 1)
        return values[0] if np.ndim(a) == 0 else values

    def _at_redshifts(self, cosmo, k, z=0.0):
        """T(k, z) of shape (n_z, *k.shape)."""
        t, omega_cdm, omega_b, _ = reference(cosmo)
        return transfer_of_k(jnp.asarray(k, dtype=float) / t, omega_cdm, omega_b) * jnp.exp(
            self.correction(cosmo, k, z)
        )


DEFAULT = TransferEmulators(EMULATOR_WEIGHTS)


def correction(cosmo, k, z):
    """y_emu(k, z) of the default set."""
    return DEFAULT.correction(cosmo, k, z)


def transfer(cosmo, k, z=0.0):
    """T(k, z) from the default set (Cosmology's transfer_function="emulator")."""
    return DEFAULT._at_redshifts(cosmo, k, z)


def clear_cache():
    """Forget loaded emulators (after retraining one), and the compiled functions that hold their weights."""
    jax.clear_caches()
    _load.cache_clear()
    emulator.cache_clear()
    _correction.cache_clear()
