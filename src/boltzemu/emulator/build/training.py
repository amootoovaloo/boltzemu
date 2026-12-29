"""Training a set's emulators and corrections on its data, with the growth convention applied. See the `emulator.build`
package docstring."""

from dataclasses import asdict
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from boltzemu.constants import EMULATORS
from boltzemu.emulator.build.runs import (
    SPLITS,
    correction_data_path,
    effective_species,
    model_data_path,
)
from boltzemu.emulator.core.setconfig import CORRECTION_INPUTS, MASSIVE_SPECIES, MODEL_INPUTS
from boltzemu.log import get

logger = get(__name__)


# training: the growth convention is applied here (CCL's growth, `growth_convention`), never stored with the data


def growth_convention():
    """What the emulators' bookkeeping depends on: the growth removed from ln T (CCL's, massive neutrinos clustering)
    and the settings of the growth equation that computes it. Recorded in every description and checked on loading."""

    from boltzemu.constants import GROWTH  # noqa: PLC0415

    return {"growth": "ccl", "growth_settings": asdict(GROWTH)}


def _expansion(values, n_massive=0, neff=None, t_ncdm=None, masses=None):
    """The background of one cosmology, as the growth equation needs it (JAX: traced values allowed)."""
    from boltzemu.background import Expansion, radiation_density  # noqa: PLC0415
    from boltzemu.constants import PHYSICS  # noqa: PLC0415

    neff = PHYSICS.n_eff if neff is None else neff
    t_ncdm = PHYSICS.neutrino_temperature_ratio if t_ncdm is None else t_ncdm
    h = values["h"]
    return Expansion(
        omega_cb=(values["omega_cdm"] + values["omega_b"]) / h**2,
        omega_r=radiation_density(h, n_massive, neff, PHYSICS.t_cmb, t_ncdm),
        h=h,
        m_nu=values.get("m_nu", 0.0) if n_massive else 0.0,
        w0=values.get("w0", -1.0),
        wa=values.get("wa", 0.0),
        n_massive=n_massive,
        n_eff=neff,
        masses=masses,
        t_ncdm=t_ncdm,
    )


def _ln_growth(expansion, z):
    """ln[D(z)/D(0)] with CCL's growth (the massive neutrinos clustering), on the redshifts z."""

    from boltzemu.backends.growth.ode import growth_of_a  # noqa: PLC0415

    d = growth_of_a(1 / (1 + jnp.asarray(z)), None, None, expansion, clustering="matter")
    return jnp.log(d / d[0])


def _batched(function, params, size=EMULATORS.baseline_batch):
    """function (one row -> array) mapped over the rows of params, vectorised by batches."""

    mapped = jax.jit(jax.vmap(function))
    return np.concatenate([np.asarray(mapped(jnp.asarray(params[i : i + size]))) for i in range(0, len(params), size)])


def model_baseline(model, k, z, params):
    r"""$\ln T_\mathrm{EH}(k) + \ln[D(z)/D(0)]$ of each cosmology of a base emulator (its reference universe).

    Shape (n, n_z, n_k).
    """

    from boltzemu.backends.transfer.eisenstein_hu import transfer_of_k  # noqa: PLC0415

    names = MODEL_INPUTS[model]
    n_massive = 3 if "m_nu" in names else 0
    k, z = jnp.asarray(k), jnp.asarray(z)

    def one(row):
        values = dict(zip(names, row))
        ln_d = _ln_growth(_expansion(values, n_massive), z)
        return jnp.log(transfer_of_k(k, values["omega_cdm"], values["omega_b"]))[None, :] + ln_d[:, None]

    return _batched(one, params)


def correction_growth(name, z, params):
    """ln[D(z)/D(0)] of the extended cosmology of each pair minus that of its reference: (n, n_z)."""

    from boltzemu.neutrinos import masses_from_shares, nu_masses  # noqa: PLC0415

    names = CORRECTION_INPUTS[name]
    z = jnp.asarray(z)

    def one(row):
        values = dict(zip(names, row))
        massive = "m_nu" in values
        reference = _expansion(values, 3 if massive else 0)
        if name == "neff":
            extended = _expansion(values, 0, neff=values["Neff"])
        elif name in ("neff_nu", "neff_single"):
            n_massive = MASSIVE_SPECIES[name]
            neff = effective_species(values["N_rel"], n_massive, values["T_ncdm"])
            extended = _expansion(values, n_massive, neff=neff, t_ncdm=values["T_ncdm"])
        elif name in ("normal", "inverted"):
            extended = _expansion(values, 3, masses=nu_masses(m_nu=values["m_nu"], mass_split=name))
        elif name == "single":
            extended = _expansion(values, 1)
        elif name == "masses":
            masses = masses_from_shares(values["m_nu"], values["lightest_share"], values["middle_share"])
            extended = _expansion(values, 3, masses=masses)
        elif name == "two_masses":  # the lightest share is zero, a massless species
            masses = masses_from_shares(values["m_nu"], 0.0, values["middle_share"])[1:]
            extended = _expansion(values, 2, masses=masses)
        else:  # neff_two_masses: the same, with N_eff and T_ncdm
            masses = masses_from_shares(values["m_nu"], 0.0, values["middle_share"])[1:]
            neff = effective_species(values["N_rel"], 2, values["T_ncdm"])
            extended = _expansion(values, 2, neff=neff, t_ncdm=values["T_ncdm"], masses=masses)
        return _ln_growth(extended, z) - _ln_growth(reference, z)

    return _batched(one, params)


def model_targets(config, model, split):
    r"""The target of one split of a base emulator, flattened over (species, $z$, $k$): shape (n, ...).

    $$
    y = \ln T - \ln T_\mathrm{EH} - \ln\frac{D(z)}{D(0)}.
    $$
    """
    stored = np.load(model_data_path(config, model, split))
    y = stored["ln_t"] - model_baseline(model, stored["k"], stored["z"], stored["params"])[:, None].astype(np.float32)
    return stored["params"], y.reshape(len(y), -1).astype(float), stored


def correction_targets(config, name, split):
    r"""The target of one split of a correction, flattened: shape (n, ...).

    $$
    \delta = (\ln T - \ln D)_\mathrm{extended} - (\ln T - \ln D)_\mathrm{reference}.
    $$
    """
    stored = np.load(correction_data_path(config, name, split))
    delta = stored["delta"] - correction_growth(name, stored["z"], stored["params"])[:, None, :, None]
    return stored["params"], delta.reshape(len(delta), -1).astype(float), stored


def _fit(names, ranges, targets, emulator):
    """PCA and network of one emulator from its (train, validation, test) targets; the largest test error."""
    from boltzemu.emulator.core import table  # noqa: PLC0415
    from boltzemu.emulator.core.pca import choose_components  # noqa: PLC0415

    (p_tr, y_tr), (p_va, y_va), (p_te, y_te) = targets
    pca, compression = choose_components(
        y_tr, y_va, emulator.pca_tolerance, emulator.max_components, emulator.pca_max_samples
    )
    coefficients = pca.encode(y_tr)
    network, _ = table.fit(names, ranges, p_tr, coefficients, pca.arrays(), p_va, y_va, emulator)
    arrays = pca.arrays()
    predicted = np.asarray(table.predict(names, ranges, network, arrays, p_te))
    error = np.abs(predicted - y_te)
    return (
        network,
        arrays,
        dict(
            n_components=int(len(pca.scale)),
            compression_error=float(compression),
            test_max_error=float(error.max()),
            test_median_error=float(np.median(error.max(axis=1))),
        ),
    )


def set_folder(config, folder=None):
    """Where the set is: folder, or the registry's place for its name. Only the place: `build` refuses to write into
    the shipped sets themselves (registry.guard), and `status` only reads."""
    from boltzemu.emulator.core.registry import destination  # noqa: PLC0415

    return Path(folder) if folder is not None else destination(config.name, overwrite_default=True)


def _write_component(path, network, arrays, description):
    from boltzemu.emulator.core import description as descriptions  # noqa: PLC0415

    path.mkdir(parents=True, exist_ok=True)
    eqx.tree_serialise_leaves(path / "network.eqx", network)
    # single precision halves the file, and changes P by less than 1e-5 %
    arrays = {**arrays, "components": np.asarray(arrays["components"], dtype=np.float32)}
    np.savez_compressed(path / "pca.npz", **arrays)
    descriptions.write(path, description)


def _conventions(kind):
    from boltzemu.emulator.core import description as descriptions  # noqa: PLC0415

    return {**descriptions.conventions(kind), **growth_convention()}


def train_model(config, model, folder):
    """Train one base emulator of the set into folder/transfer/<model>/."""
    from boltzemu.emulator.core import description as descriptions  # noqa: PLC0415

    path = Path(folder) / "transfer" / model
    data_hash = config.model_data_hash(model)
    if (path / "description.json").exists() and descriptions.read(path).get("data_hash") == data_hash:
        logger.info("%s: already trained", model)
        return path
    targets = []
    for split in SPLITS:
        params, y, stored = model_targets(config, model, split)
        targets.append((params, y))
    names, ranges = list(MODEL_INPUTS[model]), config.model_ranges(model)
    settings = config.emulator.model_copy(
        update={"width": config.models[model].width, "depth": config.models[model].depth}
    )
    network, arrays, record = _fit(names, ranges, targets, settings)
    logger.info(
        "%s: %d components, test set max |error| in ln T %.2g %%",
        model,
        record["n_components"],
        100 * record["test_max_error"],
    )
    _write_component(
        path,
        network,
        {"k": stored["k"], "z": stored["z"], **arrays},
        dict(
            kind="transfer",
            model=model,
            parameters=names,
            species=[str(s) for s in stored["species"]],
            ranges=ranges,
            width=settings.width,
            depth=settings.depth,
            conventions=_conventions("transfer"),
            provenance=descriptions.provenance(uses_class=True),
            data_hash=data_hash,
            set=config.name,
            config=dict(
                emulator=settings.model_dump(mode="json"),
                sizes=list(config.models[model].sizes),
                grids=config.grids.model_dump(mode="json"),
                seeds=list(config.seeds),
            ),
            **record,
        ),
    )
    return path


def train_correction(config, name, folder):
    """Train one correction of the set into folder/corrections/<name>/."""
    from boltzemu.emulator.core import description as descriptions  # noqa: PLC0415

    path = Path(folder) / "corrections" / name
    data_hash = config.correction_data_hash(name)
    if (path / "description.json").exists() and descriptions.read(path).get("data_hash") == data_hash:
        logger.info("%s: already trained", name)
        return path
    targets, largest = [], 0.0
    for split in SPLITS:
        params, y, stored = correction_targets(config, name, split)
        targets.append((params, y))
        largest = max(largest, float(np.abs(y).max()))
    names, ranges = list(CORRECTION_INPUTS[name]), config.correction_ranges(name)
    network, arrays, record = _fit(names, ranges, targets, config.correction_emulator)
    logger.info(
        "%s: %d components, test set max |error| in ln T %.2g %%",
        name,
        record["n_components"],
        100 * record["test_max_error"],
    )
    _write_component(
        path,
        network,
        {"k": stored["k"], "z": stored["z"], **arrays},
        dict(
            kind="correction",
            model=name,
            parameters=names,
            species=[str(s) for s in stored["species"]],
            ranges=ranges,
            width=config.correction_emulator.width,
            depth=config.correction_emulator.depth,
            conventions=_conventions("correction"),
            provenance=descriptions.provenance(uses_class=True),
            data_hash=data_hash,
            set=config.name,
            largest_correction=largest,
            config=dict(
                emulator=config.correction_emulator.model_dump(mode="json"),
                sizes=list(config.correction_sizes[name]),
                seeds=list(config.correction_seeds),
            ),
            **record,
        ),
    )
    return path
