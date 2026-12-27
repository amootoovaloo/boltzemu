"""The power-spectrum emulator: training from arrays, storage and evaluation (see the package docstring)."""

from functools import cache
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from boltzemu.emulator.core import description as descriptions, inputs as cosmology_inputs, table
from boltzemu.emulator.core.config import EmulatorConfig
from boltzemu.emulator.core.models import guard_box
from boltzemu.emulator.core.pca import choose_components
from boltzemu.emulator.core.registry import guard
from boltzemu.interpolation import linear_extrapolated
from boltzemu.log import get

logger = get(__name__)

KINDS = ("linear_power", "nonlinear_power")
PHYSICS_FIELDS = ("mass_split", "Neff", "T_ncdm", "T_CMB")


def default_physics():
    """The physics of the runs an emulator of P(k, z) learns unless told otherwise: boltzemu's (and CCL's) defaults,
    the normal hierarchy, Neff = 3.044, T_ncdm = 0.71637, T_CMB = 2.7255 K."""
    from boltzemu.constants import PHYSICS  # noqa: PLC0415

    return {
        "mass_split": "normal",
        "Neff": PHYSICS.n_eff,
        "T_ncdm": PHYSICS.neutrino_temperature_ratio,
        "T_CMB": PHYSICS.t_cmb,
    }


def check_physics(description, cosmo):
    """Refuse a cosmology whose physics differs from that of the runs the emulator learnt (its description's
    `physics`), for what is not one of its inputs: the neutrino split (with massive neutrinos), Neff, T_ncdm (with
    massive neutrinos) and T_CMB. A traced value (under jit or grad) is refused too: the emulator cannot follow it."""
    physics = description.get("physics")
    if physics is None:
        raise ValueError(
            f"the emulator '{description.get('model')}' does not record the physics of the runs it learnt "
            "(trained before boltzemu recorded it): train it again with bp.emulator.train(..., physics=)"
        )
    inputs = set(description["parameters"])
    different = []
    for name, value in physics.items():
        if name in inputs or name not in PHYSICS_FIELDS:
            continue
        if name in ("mass_split", "T_ncdm") and not cosmo.n_massive_nu:
            continue
        mine = getattr(cosmo, name)
        if name == "mass_split":
            if mine != value:
                different.append(f"mass_split {mine!r}, its runs {value!r}")
            continue
        if isinstance(mine, jax.core.Tracer) or not np.isclose(float(mine), float(value), rtol=1e-10, atol=0):
            shown = "a traced value" if isinstance(mine, jax.core.Tracer) else f"{float(mine):g}"
            different.append(f"{name} {shown}, its runs {float(value):g}")
    if different:
        raise ValueError(
            f"the emulator '{description.get('model')}' learnt other physics than this cosmology's ("
            + "; ".join(different)
            + "): train one on runs with this physics, or make it an input"
        )


class PowerEmulator:
    r"""An emulator of $P(k, z)$, linear or nonlinear (see the package docstring).

    Called as CCL's spectra, `emulator(k, a, cosmo)`, it gives $P(k, a)$ with CCL's shapes, as a backend
    (`transfer_function=`, `matter_power_spectrum=`) or as a spectrum of one's own (`p_of_k_a=`)."""

    def __init__(self, network, arrays, description, folder=None, outside_box="error"):
        if description.get("kind") not in KINDS:
            raise ValueError(f"not a power-spectrum emulator (kind {description.get('kind')!r})")
        cosmology_inputs.check(description["parameters"])
        self.network, self.arrays, self.description = network, arrays, description
        self.folder = None if folder is None else Path(folder).resolve()
        self.outside_box = outside_box

    def with_outside_box(self, outside_box):
        r"""The same emulator, with `outside_box` `"error"` or `"nan"` (`core.models.guard_box`)."""
        if outside_box == self.outside_box:
            return self
        return PowerEmulator(self.network, self.arrays, self.description, self.folder, outside_box)

    @property
    def kind(self):
        return self.description["kind"]

    @property
    def parameters(self):
        return list(self.description["parameters"])

    @property
    def ranges(self):
        return {name: tuple(bounds) for name, bounds in self.description["ranges"].items()}

    def __repr__(self):
        where = f", {str(self.folder)!r}" if self.folder else ""
        return f"PowerEmulator({self.kind!r}, parameters={self.parameters}{where})"

    def __call__(self, k, a, cosmo):
        r"""$P(k, a)$, as CCL's spectra are called, with CCL's shapes."""
        values = self._at_redshifts(cosmo, k, 1 / jnp.atleast_1d(jnp.asarray(a, dtype=float)) - 1)
        return values[0] if np.ndim(a) == 0 else values

    def _at_redshifts(self, cosmo, k, z=0.0):
        """P(k, z) of shape (n_z, *k.shape): the backend's call."""
        check_physics(self.description, cosmo)
        names, ranges = self.parameters, self.description["ranges"]
        values = cosmology_inputs.values(cosmo, names)
        grid_k, grid_z = self.arrays["k"], self.arrays["z"]
        z = jnp.atleast_1d(jnp.asarray(z, dtype=float))
        checks = [(name, value, *ranges[name]) for name, value in zip(names, values)]
        lower, upper = np.asarray(grid_z)[[0, -1]].tolist()  # concrete, also under jit
        checks.append(("z", z, lower - 1e-12, upper + 1e-12))
        flat = table.predict(
            names, ranges, self.network, self.arrays, jnp.stack([jnp.asarray(v, dtype=float) for v in values])
        )[0]
        species = self.description.get("species", ["total"])
        ln_p = flat.reshape(len(species), len(grid_z), len(grid_k))
        ln_p = ln_p[species.index(cosmo.matter) if cosmo.matter in species else 0]
        k = jnp.asarray(k, dtype=float)
        ln_grid_k = jnp.log(grid_k)
        in_k = jax.vmap(lambda row: linear_extrapolated(jnp.log(k.ravel()), ln_grid_k, row))(ln_p)  # (n_grid_z, n_k)
        if len(grid_z) == 1:
            in_kz = jnp.broadcast_to(in_k, (len(z), in_k.shape[1]))
        else:
            in_kz = jax.vmap(lambda column: jnp.interp(z, grid_z, column), in_axes=1, out_axes=1)(in_k)
        return guard_box(jnp.exp(in_kz).reshape((len(z),) + k.shape), checks, self.outside_box)

    def save(self, folder, overwrite=False, overwrite_default=False):
        """Store the emulator in `folder`: `network.eqx`, `pca.npz` (with the grids) and `description.json`."""
        folder = Path(folder)
        guard(folder, overwrite_default)
        if (folder / descriptions.FILE).exists() and not overwrite:
            raise FileExistsError(f"{folder} already holds an emulator (overwrite=True to replace it)")
        folder.mkdir(parents=True, exist_ok=True)
        eqx.tree_serialise_leaves(folder / "network.eqx", self.network)
        np.savez(folder / "pca.npz", **{name: np.asarray(v) for name, v in self.arrays.items()})
        descriptions.write(folder, {key: value for key, value in self.description.items() if key != "format_version"})
        self.folder = folder.resolve()
        return self

    @classmethod
    def load(cls, folder):
        return _load(str(Path(folder).resolve()))


@cache
def _load(folder):
    folder = Path(folder)
    description = descriptions.read(folder)
    descriptions.check_conventions(description, folder)
    with jax.ensure_compile_time_eval():  # concrete weights in the cache, even if first called under jit
        arrays = {name: jnp.asarray(v) for name, v in np.load(folder / "pca.npz").items()}
        skeleton = table.make_network(
            len(description["parameters"]),
            description["n_components"],
            description["width"],
            description["depth"],
            jax.random.PRNGKey(0),
        )
        network = eqx.tree_deserialise_leaves(folder / "network.eqx", skeleton)
    return PowerEmulator(network, arrays, description, folder)


def train(
    kind,
    inputs,
    k,
    values,
    z=None,
    *,
    validation=0.15,
    ranges=None,
    config=EmulatorConfig(),
    seed=0,
    conventions=None,
    note=None,
    physics=None,
):
    r"""Train an emulator of $P(k, z)$ from arrays.

    Args:
        kind: `"linear_power"` or `"nonlinear_power"`.
        inputs: `{name: array (n_samples,)}`, the names as in `core.inputs`; they become the emulator's parameters, in
            this order.
        k: Wavenumbers, (n_k,), in $\mathrm{Mpc}^{-1}$.
        values: $P$ in $\mathrm{Mpc}^3$, (n_samples, n_z, n_k), or (n_samples, n_k) at the single redshift `z`.
        z: Redshifts (n_z,); zero if None.
        validation: The fraction of the samples held out at random (to choose the PCA and stop the training), or
            (inputs, values) of a separate set.
        ranges: The training box per input (default: the extent of the samples).
        config: The PCA, network and optimiser settings (`core.config.EmulatorConfig`).
        seed: Of the random split.
        conventions: Recorded in the description.
        note: Recorded in the description.
        physics: The physics of the runs, for what is not an input: `mass_split`, `Neff`, `T_ncdm`, `T_CMB` (default:
            boltzemu's defaults, `default_physics()`). Recorded, and every cosmology the emulator is used with must
            match it.

    Returns:
        The PowerEmulator; save it with `.save(folder)`.
    """
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    names = list(inputs)
    cosmology_inputs.check(names)
    params = np.stack([np.asarray(inputs[name], dtype=float) for name in names], axis=1)
    k = np.asarray(k, dtype=float)
    z = np.atleast_1d(np.asarray(0.0 if z is None else z, dtype=float))
    values = np.asarray(values, dtype=float)
    values = values.reshape(len(params), len(z), len(k))
    if np.any(values <= 0):
        raise ValueError("P(k, z) must be positive (the emulator learns ln P)")
    y = np.log(values).reshape(len(params), -1)
    if isinstance(validation, tuple):
        val_inputs, val_values = validation
        params_val = np.stack([np.asarray(val_inputs[name], dtype=float) for name in names], axis=1)
        y_val = np.log(np.asarray(val_values, dtype=float).reshape(len(params_val), -1))
        params_train, y_train = params, y
    else:
        order = np.random.default_rng(seed).permutation(len(params))
        n_val = max(1, int(round(validation * len(params))))
        params_val, y_val = params[order[:n_val]], y[order[:n_val]]
        params_train, y_train = params[order[n_val:]], y[order[n_val:]]
    if ranges is None:
        ranges = {name: (float(params[:, i].min()), float(params[:, i].max())) for i, name in enumerate(names)}
    ranges = {name: [float(ranges[name][0]), float(ranges[name][1])] for name in names}
    logger.info(
        "%s emulator: %d training and %d validation samples, inputs %s, %d k x %d z",
        kind,
        len(params_train),
        len(params_val),
        ", ".join(names),
        len(k),
        len(z),
    )
    pca, compression = choose_components(
        y_train, y_val, config.pca_tolerance, config.max_components, config.pca_max_samples
    )
    logger.info("PCA: %d components, validation compression error %.2g %%", pca.components.shape[0], 100 * compression)
    network, history = table.fit(
        names, ranges, params_train, pca.encode(y_train), pca.arrays(), params_val, y_val, config
    )
    arrays = {**{name: jnp.asarray(v) for name, v in pca.arrays().items()}, "k": jnp.asarray(k), "z": jnp.asarray(z)}
    error = float(np.max(np.abs(np.asarray(table.predict(names, ranges, network, arrays, params_val)) - y_val)))
    logger.info("validation: max |error| in P over all (k, z) %.2g %%", 100 * np.expm1(error))
    description = dict(
        kind=kind,
        model=kind,
        parameters=names,
        ranges=ranges,
        species=["total"],
        target="ln P",
        n_components=int(pca.components.shape[0]),
        width=config.width,
        depth=config.depth,
        n_train=int(len(params_train)),
        n_validation=int(len(params_val)),
        compression_error=float(compression),
        validation_max_error_ln_p=error,
        conventions=dict(conventions or {}),
        provenance=descriptions.provenance(note=note),
        physics={**default_physics(), **dict(physics or {})},
        config=config.model_dump(mode="json"),
    )
    return PowerEmulator(network, arrays, description)
