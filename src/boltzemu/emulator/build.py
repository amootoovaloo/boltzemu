r"""Build an emulator set as a whole, from its configuration (`core.setconfig`): the CLASS runs of the base emulators
and the pairs of every correction, their training, the final check against CLASS, and the set's manifest.

```
boltzemu-emulator set build --config my-set.toml        # everything, resuming where it stopped
boltzemu-emulator set status --config my-set.toml       # what is built and what is left
```

Each set keeps its own training data, in `data/sets/<name>/`, which store $\ln T(k, z)$ itself, before any growth is
removed:

- `transfer/<model>/<split>.npz`: for each cosmology of a scrambled Sobol design over the model's training box,
  $\ln T$ of each species (cold dark matter and baryons, and all matter with massive neutrinos) on the set's
  $(z, k)$ grid, $T = \sqrt{[P(k, z)/k^{n_s}] / [P(k_\mathrm{norm}, 0)/k_\mathrm{norm}^{n_s}]}$;
- `corrections/<name>/<split>.npz`: for each point of a correction's box, $\ln T_\mathrm{extended} -
  \ln T_\mathrm{reference}$ of a pair of CLASS runs, the reference being three equal masses, $N_\mathrm{eff} = 3.044$
  and the default neutrino temperature (`pair_options`).

Every file records the hash of what it was made with (`SetConfig.model_data_hash`, `correction_data_hash`): resuming
keeps only data made with the same recipe, and CLASS runs are saved by chunks, so that a build that stops loses at
most one chunk. The growth convention is applied when training, never stored: a change to it means retraining, not
new CLASS runs.
"""

import os
import warnings
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from scipy.stats import qmc

from boltzemu.backends import class_runs
from boltzemu.constants import CLASS, EMULATORS, SET_BUILD
from boltzemu.emulator.core.paths import DATA
from boltzemu.emulator.core.setconfig import CORRECTION_INPUTS, MASSIVE_SPECIES, MODEL_INPUTS
from boltzemu.log import get, progress

logger = get(__name__)
SPLITS = ("train", "validation", "test")


def data_folder(config):
    """The set's training data: data/sets/<name>/."""
    return DATA / "sets" / config.name


def species(model):
    """The spectra of a model: cold dark matter and baryons, and all matter with massive neutrinos."""
    return ("cb", "total") if "m_nu" in MODEL_INPUTS[model] else ("cb",)


def grids(config, corrections=False):
    """The (k, z) grids of the set's base emulators, or of its corrections."""
    g = config.grids
    k = np.logspace(np.log10(g.k_min), np.log10(g.k_max), g.n_k)
    z = np.linspace(0.0, g.z_max, g.n_z_corrections if corrections else g.n_z)
    return k, z


def sobol(ranges, n, seed):
    """n scrambled Sobol points over a box {name: (low, high)}: shape (n, len(ranges))."""
    bounds = np.array(list(ranges.values()), dtype=float)
    unit = qmc.Sobol(d=len(bounds), scramble=True, seed=seed).random(n)
    return bounds[:, 0] + unit * (bounds[:, 1] - bounds[:, 0])


def class_ln_transfer(options, k, z, n_s, names):
    """ln T(k, z) of one CLASS run (`class_runs.settings` options) for each species of names ("cb", "total"), each
    normalised at CLASS.k_norm and z = 0: (n_species, n_z, n_k). Without massive neutrinos "cb" is all matter."""
    from classy import Class  # noqa: PLC0415 (optional dependency, imported once OMP_NUM_THREADS is set)

    c = Class()
    c.set({**class_runs.settings(**options, n_s=n_s), "z_max_pk": z[-1]})
    c.compute()
    total, cb = (np.asarray(p).reshape(len(z), len(k)) for p in c.get_pk_arrays(k, z, len(k), len(z), False))
    massive = options.get("n_massive", 0) > 0
    result = []
    for name in names:
        use_cb = massive and name == "cb"
        norm = class_runs.linear_power(c, CLASS.k_norm, 0.0, cb=use_cb)[0] / CLASS.k_norm**n_s
        result.append(0.5 * np.log((cb if use_cb else total) / k**n_s / norm))
    c.struct_cleanup()
    return np.array(result)


def model_options(model, row):
    """The `class_runs.settings` options of one point of a base emulator's design: its reference universe (three
    equal masses with massive neutrinos)."""
    values = dict(zip(MODEL_INPUTS[model], (float(v) for v in row)))
    if "m_nu" in values:
        values["n_massive"] = 3
    return values


def _model_ln_transfer(row, model, k, z, n_s):
    return class_ln_transfer(model_options(model, row), k, z, n_s, species(model)).astype(np.float32)


def _one_thread():
    os.environ["OMP_NUM_THREADS"] = "1"
    warnings.filterwarnings("ignore")


def _valid(path, data_hash):
    """True if path holds data made with this recipe."""
    if not Path(path).exists():
        return False
    try:
        return str(np.load(path)["data_hash"]) == data_hash
    except (OSError, KeyError, ValueError):
        return False


def model_data_path(config, model, split):
    return data_folder(config) / "transfer" / model / f"{split}.npz"


def generate_model_data(config, model, split):
    r"""The CLASS runs of one split of a base emulator: $\ln T$ of each species, saved by chunks of
    `EMULATORS.runs_per_chunk` runs (kept on resuming if made with the same recipe), then merged."""
    path = model_data_path(config, model, split)
    data_hash = config.model_data_hash(model)
    if _valid(path, data_hash):
        logger.info("%s %s: already generated", model, split)
        return path
    index = SPLITS.index(split)
    n, seed = config.models[model].sizes[index], config.seeds[index]
    params = sobol(config.model_ranges(model), n, seed)
    k, z = grids(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    chunk = EMULATORS.runs_per_chunk
    parts = []
    with ProcessPoolExecutor(max_workers=config.workers, initializer=_one_thread) as pool:
        for start in range(0, n, chunk):
            part = path.with_name(f"{split}.part{start:06d}.npz")
            parts.append(part)
            if _valid(part, data_hash):
                continue
            rows = params[start : start + chunk]
            runs = pool.map(partial(_model_ln_transfer, model=model, k=k, z=z, n_s=config.grids.n_s), rows, chunksize=4)
            label = f"{config.name} {model} {split}: CLASS runs {start + 1}-{start + len(rows)} of {n}"
            np.savez(
                part, ln_t=np.array(list(progress(runs, label, total=len(rows), logger=logger))), data_hash=data_hash
            )
    ln_t = np.concatenate([np.load(part)["ln_t"] for part in parts])
    np.savez(
        path,
        params=params,
        k=k,
        z=z,
        ln_t=ln_t,
        parameters=np.array(MODEL_INPUTS[model]),
        species=np.array(species(model)),
        data_hash=data_hash,
    )
    for part in parts:
        part.unlink()
    logger.info("%s %s: %d CLASS runs -> %s", model, split, n, path)
    return path


def load_model_data(model, split, config=None):
    """One split of a base emulator's CLASS runs: params (n, n_inputs), k, z, ln_t (n, n_species, n_z, n_k), the
    parameter and species names, and transfer = exp(ln_t). config: the set's (the shipped default's when None)."""
    from boltzemu.emulator.core.setconfig import load_set_config  # noqa: PLC0415

    stored = dict(np.load(model_data_path(config or load_set_config(), model, split)))
    stored["transfer"] = np.exp(stored["ln_t"].astype(float))
    return stored


def generate_all_model_data(config):
    """Every split of every base emulator of the set, the smallest models first."""
    for model in sorted(config.models, key=lambda m: config.models[m].sizes[0]):
        for split in SPLITS:
            generate_model_data(config, model, split)


# ---------------------------------------------------------------------------------------------------------------------
# the corrections' pairs of CLASS runs


def correction_design(config, name, split):
    """The points of one split of a correction: scrambled Sobol over its box (every point valid: with massive
    neutrinos, N_eff enters through the massless species N_rel >= 0, CCL's rule)."""
    index = SPLITS.index(split)
    n, seed = config.correction_sizes[name][index], config.correction_seeds[index]
    return sobol(config.correction_ranges(name), n, seed)


def effective_species(n_rel, n_massive, t_ncdm):
    r"""$N_\mathrm{eff} = N_\mathrm{rel} + n (T_\mathrm{ncdm}/T_0)^4$: the inverse of `background.massless_species`."""
    from boltzemu.background import massive_weight  # noqa: PLC0415

    return n_rel + n_massive * massive_weight(t_ncdm)


def pair_options(name, values):
    """The `class_runs.settings` options of the extended cosmology of a correction and of its reference (three equal
    masses with massive neutrinos, N_eff = 3.044, the default neutrino temperature)."""
    from boltzemu.neutrinos import masses_from_shares  # noqa: PLC0415

    values = dict(values)
    neff, t_ncdm = values.pop("Neff", None), values.pop("T_ncdm", None)
    if "N_rel" in values:
        neff = effective_species(values.pop("N_rel"), MASSIVE_SPECIES[name], t_ncdm)
    shares = (values.pop("lightest_share", 0.0), values.pop("middle_share", None))
    reference = dict(values, n_massive=3) if "m_nu" in values else dict(values)
    if name == "neff":
        return dict(reference, N_eff=neff), reference
    if name == "neff_nu":
        return dict(reference, N_eff=neff, T_ncdm=t_ncdm), reference
    if name == "neff_single":
        return dict(reference, N_eff=neff, T_ncdm=t_ncdm, mass_split="single", n_massive=1), reference
    if name in ("masses", "two_masses", "neff_two_masses"):  # zero masses are massless species, as in CCL
        masses = tuple(float(m) for m in np.asarray(masses_from_shares(values["m_nu"], *shares)) if m > 0)
        extended = dict(reference, n_massive=len(masses), masses=masses)
        if name == "neff_two_masses":
            extended.update(N_eff=neff, T_ncdm=t_ncdm)
        return extended, reference
    return dict(reference, mass_split=name, n_massive=1 if name == "single" else 3), reference


def correction_species(name):
    return ("cb",) if name == "neff" else ("cb", "total")


def _pair_difference(row, name, k, z, n_s):
    """ln T of the extended cosmology minus that of its reference, for each species: (n_species, n_z, n_k)."""
    extended, reference = pair_options(name, dict(zip(CORRECTION_INPUTS[name], (float(v) for v in row))))
    names = correction_species(name)
    return (class_ln_transfer(extended, k, z, n_s, names) - class_ln_transfer(reference, k, z, n_s, names)).astype(
        np.float32
    )


def correction_data_path(config, name, split):
    return data_folder(config) / "corrections" / name / f"{split}.npz"


def generate_correction_data(config, name, split):
    """The pairs of CLASS runs of one split of a correction: the raw ln T_extended - ln T_reference (the growth is
    removed when training), saved by chunks, then merged."""
    path = correction_data_path(config, name, split)
    data_hash = config.correction_data_hash(name)
    if _valid(path, data_hash):
        logger.info("%s %s: already generated", name, split)
        return path
    params = correction_design(config, name, split)
    k, z = grids(config, corrections=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    parts = []
    with ProcessPoolExecutor(max_workers=config.workers, initializer=_one_thread) as pool:
        for start in range(0, len(params), SET_BUILD.correction_chunk):
            part = path.with_name(f"{split}.part{start:06d}.npz")
            parts.append(part)
            if _valid(part, data_hash):
                continue
            rows = params[start : start + SET_BUILD.correction_chunk]
            runs = pool.map(partial(_pair_difference, name=name, k=k, z=z, n_s=config.grids.n_s), rows, chunksize=2)
            label = f"{config.name} {name} {split}: pairs {start + 1}-{start + len(rows)} of {len(params)}"
            np.savez(
                part, delta=np.array(list(progress(runs, label, total=len(rows), logger=logger))), data_hash=data_hash
            )
    delta = np.concatenate([np.load(part)["delta"] for part in parts])
    np.savez(
        path,
        params=params,
        k=k,
        z=z,
        delta=delta,
        parameters=np.array(CORRECTION_INPUTS[name]),
        species=np.array(correction_species(name)),
        data_hash=data_hash,
    )
    for part in parts:
        part.unlink()
    logger.info("%s %s: %d pairs -> %s", name, split, len(params), path)
    return path


def generate_all_correction_data(config):
    for name in config.corrections():
        for split in SPLITS:
            generate_correction_data(config, name, split)


# ---------------------------------------------------------------------------------------------------------------------
# training: the growth convention is applied here (CCL's growth, `growth_convention`), never stored with the data


def growth_convention():
    """What the emulators' bookkeeping depends on: the growth removed from ln T (CCL's, massive neutrinos clustering)
    and the settings of the growth equation that computes it. Recorded in every description and checked on loading."""
    from dataclasses import asdict  # noqa: PLC0415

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
    import jax.numpy as jnp  # noqa: PLC0415

    from boltzemu.backends.growth.ode import growth_of_a  # noqa: PLC0415

    d = growth_of_a(1 / (1 + jnp.asarray(z)), None, None, expansion, clustering="matter")
    return jnp.log(d / d[0])


def _batched(function, params, size=EMULATORS.baseline_batch):
    """function (one row -> array) mapped over the rows of params, vectorised by batches."""
    import jax  # noqa: PLC0415
    import jax.numpy as jnp  # noqa: PLC0415

    mapped = jax.jit(jax.vmap(function))
    return np.concatenate([np.asarray(mapped(jnp.asarray(params[i : i + size]))) for i in range(0, len(params), size)])


def model_baseline(model, k, z, params):
    """ln T_EH(k) + ln[D(z)/D(0)] of each cosmology of a base emulator (its reference universe): (n, n_z, n_k)."""
    import jax.numpy as jnp  # noqa: PLC0415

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
    import jax.numpy as jnp  # noqa: PLC0415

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
    """y = ln T - ln T_EH - ln[D/D(0)] of one split of a base emulator, flattened over (species, z, k): (n, ...)."""
    stored = np.load(model_data_path(config, model, split))
    y = stored["ln_t"] - model_baseline(model, stored["k"], stored["z"], stored["params"])[:, None].astype(np.float32)
    return stored["params"], y.reshape(len(y), -1).astype(float), stored


def correction_targets(config, name, split):
    """delta = (ln T - ln D)_extended - (ln T - ln D)_reference of one split of a correction, flattened: (n, ...)."""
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
    the shipped default set itself (registry.guard), and `status` only reads."""
    from boltzemu.emulator.core.registry import destination  # noqa: PLC0415

    return Path(folder) if folder is not None else destination(config.name, overwrite_default=True)


def _write_component(path, network, arrays, description):
    import equinox as eqx  # noqa: PLC0415

    from boltzemu.emulator.core import description as descriptions  # noqa: PLC0415

    path.mkdir(parents=True, exist_ok=True)
    eqx.tree_serialise_leaves(path / "network.eqx", network)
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


# ---------------------------------------------------------------------------------------------------------------------
# the manifest, the final check, the whole build

MANIFEST = "set.json"


def write_manifest(config, folder, check=None):
    """The set's manifest, folder/set.json: its configuration, every component (box, test error, data hash), the
    conventions, the final check and the provenance. A family whose set has one is used as a whole."""
    import json  # noqa: PLC0415

    from boltzemu.emulator.core import description as descriptions  # noqa: PLC0415
    from boltzemu.emulator.core.setconfig import reference  # noqa: PLC0415

    folder = Path(folder)
    components = {}
    for kind in ("transfer", "corrections"):
        for path in sorted((folder / kind).glob("*/description.json")):
            d = descriptions.read(path.parent)
            components[f"{kind}/{d['model']}"] = {
                key: d.get(key)
                for key in (
                    "parameters",
                    "ranges",
                    "species",
                    "n_components",
                    "test_max_error",
                    "test_median_error",
                    "largest_correction",
                    "data_hash",
                )
            }
    manifest = dict(
        format_version=SET_BUILD.manifest_version,
        name=config.name,
        config=config.model_dump(mode="json"),
        conventions={**descriptions.conventions("transfer"), **growth_convention()},
        reference=reference(),
        components=components,
        check=check,
        provenance=descriptions.provenance(uses_class=True),
    )
    (folder / MANIFEST).write_text(json.dumps(manifest, indent=2))
    return folder / MANIFEST


def read_manifest(folder):
    import json  # noqa: PLC0415

    path = Path(folder) / MANIFEST
    if not path.exists():
        raise FileNotFoundError(
            f"{Path(folder)} holds no emulator set ({MANIFEST} is missing): build one with "
            "boltzemu-emulator set build --config <file>"
        )
    manifest = json.loads(path.read_text())
    if manifest.get("format_version", 0) > SET_BUILD.manifest_version:
        raise ValueError(
            f"{path} has format_version {manifest['format_version']}; this boltzemu reads up to "
            f"{SET_BUILD.manifest_version}"
        )
    return manifest


def _check_k():
    return np.geomspace(SET_BUILD.check_k_min, SET_BUILD.check_k_max, SET_BUILD.check_n_k)


def _check_cases(
    config,
    n_per_model=SET_BUILD.check_per_model,
    n_combinations=SET_BUILD.check_combinations,
    seed=SET_BUILD.check_seed,
):
    """The cosmologies of the final check: for each model, Sobol points inside its prior; with massive neutrinos,
    combinations of every split and list with N_eff, T_ncdm and dark energy (the widest model's prior)."""
    cases = []
    for model in config.models:
        priors = {p: config.priors[p] for p in MODEL_INPUTS[model]}
        for row in sobol(priors, n_per_model, seed):
            cases.append((model, dict(zip(priors, row)), {}))
    neutrino_models = [m for m in ("nu_w0wa", "nu_w", "nu") if m in config.models]
    if not neutrino_models:
        return cases
    model = neutrino_models[0]
    names = (*MODEL_INPUTS[model], "Neff", "T_ncdm", "split", "share_1", "share_2")
    priors = {p: config.priors[p] for p in MODEL_INPUTS[model]}
    priors.update(
        Neff=config.priors["Neff"],
        T_ncdm=config.priors["T_ncdm"],
        split=(0.0, 5.0),
        share_1=(0.0, 1.0),
        share_2=(0.0, 1.0),
    )
    from boltzemu.background import massless_species  # noqa: PLC0415
    from boltzemu.neutrinos import masses_from_shares, minimum_sum  # noqa: PLC0415

    splits = ("normal", "inverted", "single", "masses", "two_masses")
    for row in sobol(priors, 4 * n_combinations, seed + 1):
        values = dict(zip(names, row))
        split = splits[min(int(values.pop("split")), 4)]
        s1, s2 = values.pop("share_1"), values.pop("share_2")
        neff, t_ncdm = values.pop("Neff"), values.pop("T_ncdm")
        n_massive = {"single": 1, "two_masses": 2}.get(split, 3)
        if massless_species(neff, n_massive, t_ncdm) < 0:
            continue
        extra = dict(Neff=neff, T_ncdm=t_ncdm)
        if split in ("normal", "inverted"):
            if values["m_nu"] < minimum_sum(split) * 1.001:
                continue
            extra["mass_split"] = split
        elif split == "single":
            extra["mass_split"] = "single"
        elif split == "masses":
            values["m_nu"] = [float(m) for m in np.asarray(masses_from_shares(values["m_nu"], s1, s2))]
        else:
            values["m_nu"] = [float(m) for m in np.asarray(masses_from_shares(values["m_nu"], 0.0, s2))[1:]]
        cases.append((model + " with " + split, values, extra))
        if len(cases) >= n_per_model * len(config.models) + n_combinations:
            break
    return cases


def _check_one(case, folder):
    """Largest |P_emulated / P_CLASS - 1| of one cosmology, for each species, both normalised to CLASS's sigma8."""
    import boltzemu as bp  # noqa: PLC0415
    from boltzemu.backends import class_runs  # noqa: PLC0415
    from boltzemu.backends.transfer.emulator import TransferEmulators  # noqa: PLC0415

    label, values, extra = case
    family = TransferEmulators(Path(folder) / "transfer")
    base = dict(values)
    cosmo = bp.Cosmology(**base, n_s=0.965, A_s=2.1e-9, transfer_function=family, **extra)
    run = class_runs.for_cosmology(cosmo, A_s=2.1e-9)
    errors = {}
    species = (("cb", True), ("total", False)) if cosmo.n_massive_nu else (("cb", False),)
    for matter, cb in species:
        sigma8 = run.sigma8_cb() if cb else run.sigma8()
        mine = bp.Cosmology(**base, n_s=0.965, sigma8=sigma8, transfer_function=family, matter=matter, **extra)
        ours = np.asarray(mine.linear_matter_power(_check_k(), 1 / (1 + np.asarray(SET_BUILD.check_redshifts))))
        theirs = np.array([class_runs.linear_power(run, _check_k(), z, cb=cb) for z in SET_BUILD.check_redshifts])
        errors[matter] = float(np.abs(ours / theirs - 1).max())
    run.struct_cleanup()
    return label, errors


def check(config, folder, n_per_model=SET_BUILD.check_per_model, n_combinations=SET_BUILD.check_combinations):
    """The final check of a set: fresh CLASS runs of the full linear spectrum, base emulator and corrections
    together, inside the prior, for every model and for combinations of the splits and lists with N_eff, T_ncdm and
    dark energy. Returns {label: largest error}, the largest of all, and whether it is within config.tolerance."""
    cases = _check_cases(config, n_per_model, n_combinations)
    results = {}
    for case in progress(cases, f"{config.name}: final check against CLASS", total=len(cases), logger=logger):
        label, errors = _check_one(case, folder)
        group = label.split(" with ")[0] if " with " not in label else label
        results[group] = max(results.get(group, 0.0), *errors.values())
    largest = max(results.values())
    summary = dict(
        cases=len(cases),
        largest_error=largest,
        tolerance=config.tolerance,
        passed=bool(largest <= config.tolerance),
        redshifts=list(SET_BUILD.check_redshifts),
        k_range=[float(_check_k()[0]), float(_check_k()[-1])],
        by_group=results,
    )
    logger.info(
        "%s: final check, largest |P / P_CLASS - 1| %.3g %% over %d cosmologies (tolerance %.3g %%): %s",
        config.name,
        100 * largest,
        len(cases),
        100 * config.tolerance,
        "passed" if summary["passed"] else "FAILED",
    )
    return summary


def build(
    config,
    folder=None,
    overwrite_default=False,
    check_per_model=SET_BUILD.check_per_model,
    check_combinations=SET_BUILD.check_combinations,
):
    """Everything: the CLASS runs of the base emulators and of every correction, their training, the manifest and
    the final check (`check_per_model` and `check_combinations` cosmologies). Resumes where it stopped. Returns the
    set's folder."""
    from boltzemu.emulator.core.registry import guard  # noqa: PLC0415

    folder = set_folder(config, folder)
    guard(folder, overwrite_default)
    generate_all_model_data(config)
    generate_all_correction_data(config)
    for model in sorted(config.models, key=lambda m: config.models[m].sizes[0]):
        train_model(config, model, folder)
    for name in config.corrections():
        train_correction(config, name, folder)
    write_manifest(config, folder)
    summary = check(config, folder, check_per_model, check_combinations)
    write_manifest(config, folder, check=summary)
    if not summary["passed"]:
        logger.warning(
            "%s: the final check exceeds the tolerance; the set is written, its manifest says so", config.name
        )
    return folder


def status(config, folder=None):
    """What is built and what is left: {component: state}."""
    from boltzemu.emulator.core import description as descriptions  # noqa: PLC0415

    folder = set_folder(config, folder)
    state = {}
    for model in config.models:
        data = all(_valid(model_data_path(config, model, s), config.model_data_hash(model)) for s in SPLITS)
        path = folder / "transfer" / model
        trained = (path / "description.json").exists() and descriptions.read(path).get(
            "data_hash"
        ) == config.model_data_hash(model)
        state[f"transfer/{model}"] = "trained" if trained else "data ready" if data else "to generate"
    for name in config.corrections():
        data = all(_valid(correction_data_path(config, name, s), config.correction_data_hash(name)) for s in SPLITS)
        path = folder / "corrections" / name
        trained = (path / "description.json").exists() and descriptions.read(path).get(
            "data_hash"
        ) == config.correction_data_hash(name)
        state[f"corrections/{name}"] = "trained" if trained else "data ready" if data else "to generate"
    manifest = folder / MANIFEST
    state["check"] = "not run"
    if manifest.exists():
        check_result = read_manifest(folder).get("check")
        if check_result:
            state["check"] = (
                f"{'passed' if check_result['passed'] else 'FAILED'}, largest error "
                f"{100 * check_result['largest_error']:.3g} %"
            )
    return state
