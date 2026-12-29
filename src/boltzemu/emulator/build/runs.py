"""The training data of a set: the CLASS runs of its base emulators and the pairs of its corrections. See the
`emulator.build` package docstring."""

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


def sobol(ranges, n, seed, log_sampled=()):
    """n scrambled Sobol points over a box {name: (low, high)}: shape (n, len(ranges)). They are uniform in each input,
    or in its logarithm for those of log_sampled."""
    bounds = np.array(list(ranges.values()), dtype=float)
    unit = qmc.Sobol(d=len(bounds), scramble=True, seed=seed).random(n)
    points = bounds[:, 0] + unit * (bounds[:, 1] - bounds[:, 0])
    for i, name in enumerate(ranges):
        if name in log_sampled:
            low, high = bounds[i]
            points[:, i] = np.clip(low * (high / low) ** unit[:, i], low, high)  # clip: rounding at the ends
    return points


def _computed(settings):
    r"""A computed CLASS run. At rare isolated points, by a coincidence of rounding, CLASS cannot start the integration
    of one wavenumber: the run is then tried again with $\omega_\mathrm{cdm}$ shifted by a relative `CLASS.retry_shift`,
    which changes $P$ far less than the emulators' errors."""
    from classy import Class, CosmoComputationError  # noqa: PLC0415 (optional; imported once OMP_NUM_THREADS is set)

    for attempt in range(CLASS.retries + 1):
        c = Class()
        c.set({**settings, "omega_cdm": settings["omega_cdm"] * (1 + attempt * CLASS.retry_shift)})
        try:
            c.compute()
            return c
        except CosmoComputationError:
            c.struct_cleanup()
            if attempt == CLASS.retries:
                raise
            logger.warning("CLASS failed for %s: trying again, omega_cdm shifted slightly", settings)


def class_ln_transfer(options, k, z, n_s, names):
    """ln T(k, z) of one CLASS run (`class_runs.settings` options) for each species of names ("cb", "total"), each
    normalised at CLASS.k_norm and z = 0: (n_species, n_z, n_k). Without massive neutrinos "cb" is all matter."""
    c = _computed({**class_runs.settings(**options, n_s=n_s), "z_max_pk": z[-1]})
    total, cb = (np.asarray(p).reshape(len(z), len(k)) for p in c.get_pk_arrays(k, z, len(k), len(z), False))
    massive = options.get("n_massive", 0) > 0
    result = []
    for name in names:
        use_cb = massive and name == "cb"
        norm = class_runs.linear_power(c, CLASS.k_norm, 0.0, cb=use_cb)[0] / CLASS.k_norm**n_s
        p = np.array(cb if use_cb else total)
        # in a small universe CLASS's grid starts above our lowest k, where its tables are zero: extrapolated by CLASS
        below = (p <= 0).any(axis=0)
        if below.any():
            p[:, below] = [class_runs.linear_power(c, k[below], zi, cb=use_cb) for zi in z]
        result.append(0.5 * np.log(p / k**n_s / norm))
    c.struct_cleanup()
    if not np.isfinite(result).all():
        raise ValueError(f"CLASS gave a spectrum that is not finite and positive for {options}")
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
    params = sobol(config.model_ranges(model), n, seed, config.log_sampled)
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
    r"""One split of a base emulator's CLASS runs.

    Returns the parameters, shape (n, n_inputs), `k`, `z`, $\ln T$ (`ln_t`, shape (n, n_species, n_z, n_k)), the
    parameter and species names, and $T$ itself (`transfer`). `config` is the set's (the shipped default's when
    `None`).
    """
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
    r"""The points of one split of a correction: a scrambled Sobol design over its box.

    Every point is valid: with massive neutrinos, $N_\mathrm{eff}$ enters through the massless species,
    $N_\mathrm{rel} \ge 0$, CCL's rule.
    """
    index = SPLITS.index(split)
    n, seed = config.correction_sizes[name][index], config.correction_seeds[index]
    return sobol(config.correction_ranges(name), n, seed, config.log_sampled)


def effective_species(n_rel, n_massive, t_ncdm):
    r"""The inverse of `background.massless_species`:

    $$
    N_\mathrm{eff} = N_\mathrm{rel} + n \left(\frac{T_\mathrm{ncdm}}{T_0}\right)^4.
    $$
    """
    from boltzemu.background import massive_weight  # noqa: PLC0415

    return n_rel + n_massive * massive_weight(t_ncdm)


def pair_options(name, values):
    r"""The `class_runs.settings` options of a correction's extended cosmology and of its reference.

    The reference has three equal masses with massive neutrinos, $N_\mathrm{eff} = 3.044$ and the default neutrino
    temperature.
    """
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
