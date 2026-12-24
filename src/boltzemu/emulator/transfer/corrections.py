r"""Corrections to the transfer emulators for physics they were not trained on: a neutrino mass hierarchy, one massive
species, any list of masses, and $N_\mathrm{eff}$.

The transfer emulators give

$$
y(k, z) = \ln\frac{T(k, z)}{T_\mathrm{EH}(k)} - \ln\frac{D(z)}{D(0)}
$$

for equal neutrino masses and $N_\mathrm{eff} = 3.044$. A correction is the change of $y$ from the reference
cosmology to the extended one,

$$
\delta(k, z) = y_\mathrm{extended}(k, z) - y_\mathrm{reference}(k, z),
$$

at the same $\omega_\mathrm{cdm}$, $\omega_b$, $h$ and $\sum m_\nu$, learnt from pairs of CLASS runs, so that what
the two runs share (their numerical errors included) cancels. It is small and smooth: a few hundred pairs are
enough, where a new emulator would need thousands of runs. It hardly depends on dark energy (the change of $P(k)$
by $N_\mathrm{eff}$ is the same to 0.001% with $w_0 = -0.7$, $w_a = -1$), so one correction serves every model.

| Correction | Extended cosmology | Reference |
|---|---|---|
| `normal`, `inverted` | three masses with the measured splittings | three equal masses |
| `single` | one massive and two massless species | three equal masses |
| `masses` | any three masses, by their sum and two shares (`neutrinos.mass_shares`) | three equal masses |
| `two_masses` | two massive species and one massless, by their sum and the middle share | three equal masses |
| `n_eff` | $N_\mathrm{eff}$, without massive neutrinos | $N_\mathrm{eff} = 3.044$ |
| `n_eff_nu` | $N_\mathrm{eff}$, with three equal masses | $N_\mathrm{eff} = 3.044$ |

The other extensions need no training (`backends.transfer.emulator`): a change of $T_\mathrm{CMB}$ is an exact
rescaling, and curvature acts through the growth and, near the curvature scale, through a known factor. Each
correction is a folder of the family `<set>/corrections/`, a table emulator (`core.table`) of kind `"correction"`,
loaded by `transfer.network.load_correction`.
"""

import os
import warnings
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import qmc

from boltzemu.backends import class_runs
from boltzemu.backends.growth.ode import growth_of_a
from boltzemu.background import Expansion, radiation_density
from boltzemu.constants import CLASS, EMULATORS, PHYSICS
from boltzemu.emulator.core import description as descriptions, table
from boltzemu.emulator.core.config import CorrectionConfig
from boltzemu.emulator.core.paths import DATA
from boltzemu.emulator.core.pca import choose_components
from boltzemu.emulator.core.priors import CORRECTIONS, correction_ranges
from boltzemu.emulator.core.registry import guard
from boltzemu.log import get, progress
from boltzemu.neutrinos import masses_from_shares, nu_masses

logger = get(__name__)


def species(name):
    r"""The spectra a correction covers: `"cb"` and `"total"` with massive neutrinos, one spectrum without."""
    return ("cb", "total") if "m_nu" in CORRECTIONS[name] else ("cb",)


def design(name, n, seed):
    r"""$n$ scrambled Sobol points of the correction's box: shape (n, n_inputs)."""
    bounds = np.array(list(correction_ranges(name).values()))
    unit = qmc.Sobol(d=len(bounds), scramble=True, seed=seed).random(n)
    return bounds[:, 0] + unit * (bounds[:, 1] - bounds[:, 0])


def pair(name, row):
    r"""The CLASS options (`class_runs.settings`) of the extended cosmology and of its reference."""
    values = {p: float(v) for p, v in zip(CORRECTIONS[name], row)}
    n_eff = values.pop("N_eff", PHYSICS.n_eff)
    shares = (values.pop("lightest_share", 0.0), values.pop("middle_share", None))
    reference = dict(values, n_massive=EMULATORS.n_massive_nu) if "m_nu" in values else dict(values)
    if name in ("masses", "two_masses"):                  # zero masses are massless species, as in CCL
        masses = tuple(float(m) for m in np.asarray(masses_from_shares(values["m_nu"], *shares)) if m > 0)
        return dict(reference, n_massive=len(masses), masses=masses), reference
    if name in ("n_eff", "n_eff_nu"):
        return dict(reference, N_eff=n_eff), reference
    return dict(reference, mass_split=name, n_massive=1 if name == "single" else EMULATORS.n_massive_nu), reference


def _class_ln_transfer(options, k, z, n_s, names):
    """ln T(k, z) of one CLASS run for each species, normalised at CLASS.k_norm and z = 0."""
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


def _class_difference(row, name, k, z, n_s):
    extended, reference = pair(name, row)
    return (_class_ln_transfer(extended, k, z, n_s, species(name))
            - _class_ln_transfer(reference, k, z, n_s, species(name))).astype(np.float32)


def _growth_difference(name, z, params):
    """ln[D(z) / D(0)] of the extended cosmologies minus that of their references: shape (n, n_z)."""
    names = CORRECTIONS[name]

    def ln_growth(values, extended):
        p = dict(zip(names, values))
        split = name if extended and name in ("normal", "inverted", "single", "masses", "two_masses") else "equal"
        n_eff = p.get("N_eff", PHYSICS.n_eff) if extended else PHYSICS.n_eff
        n_massive = 0 if "m_nu" not in p else 1 if split == "single" else EMULATORS.n_massive_nu
        masses = nu_masses(m_nu=p["m_nu"], mass_split=split) if split in ("normal", "inverted") else None
        if split in ("masses", "two_masses"):          # a zero mass: a massless species, as in CLASS's run
            masses = masses_from_shares(p["m_nu"], p.get("lightest_share", 0.0), p["middle_share"])
        expansion = Expansion(omega_cb=(p["omega_cdm"] + p["omega_b"]) / p["h"] ** 2,
                              omega_r=radiation_density(p["h"], n_massive, n_eff), h=p["h"], m_nu=p.get("m_nu", 0.0),
                              n_massive=n_massive, n_eff=n_eff, masses=masses)
        d = growth_of_a(1 / (1 + jnp.asarray(z)), None, None, expansion)
        return jnp.log(d / d[0])

    batched = jax.jit(jax.vmap(lambda values: ln_growth(values, True) - ln_growth(values, False)))
    return np.concatenate([np.asarray(batched(jnp.asarray(params[i:i + EMULATORS.baseline_batch])))
                           for i in range(0, len(params), EMULATORS.baseline_batch)])


def _one_thread():
    os.environ["OMP_NUM_THREADS"] = "1"
    warnings.filterwarnings("ignore", category=FutureWarning)


def generate(name, config=None):
    r"""The training, validation and test sets of a correction, from pairs of CLASS runs, in one file,
    `data/corrections/<name>.npz`.
    """
    config = CorrectionConfig(name=name) if config is None else config
    k = np.logspace(np.log10(config.k_min), np.log10(config.k_max), config.n_k)
    z = np.linspace(0.0, config.z_max, config.n_z)
    stored = dict(k=k, z=z, parameters=np.array(CORRECTIONS[name]), species=np.array(species(name)))
    with ProcessPoolExecutor(max_workers=config.workers, initializer=_one_thread) as pool:
        for label, n, seed in zip(("train", "validation", "test"), config.sizes, config.seeds):
            params = design(name, n, seed)
            runs = pool.map(partial(_class_difference, name=name, k=k, z=z, n_s=config.n_s), params, chunksize=2)
            delta = np.array(list(progress(runs, f"{name} {label}: pairs of CLASS runs", total=n, logger=logger)))
            stored[f"params_{label}"] = params
            stored[f"y_{label}"] = (delta - _growth_difference(name, z, params)[:, None, :, None]).astype(np.float32)
    path = DATA / "corrections" / f"{name}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **stored)
    return path


def train(name, config=None):
    r"""Fit the network of a correction to its stored sets.

    Returns:
        (network, PCA arrays with the grids, description); the description holds the largest error over the test set.
    """
    config = CorrectionConfig(name=name) if config is None else config
    stored = np.load(DATA / "corrections" / f"{name}.npz")
    y = {label: stored[f"y_{label}"].astype(float).reshape(len(stored[f"y_{label}"]), -1)
         for label in ("train", "validation", "test")}
    names, ranges = list(CORRECTIONS[name]), correction_ranges(name)
    settings = config.emulator
    pca, compression = choose_components(y["train"], y["validation"], settings.pca_tolerance, settings.max_components,
                                         settings.pca_max_samples)
    logger.info("%s: %d components, compression error %.2g %%", name, len(pca.scale), 100 * compression)
    network, _ = table.fit(names, ranges, stored["params_train"], pca.encode(y["train"]), pca.arrays(),
                           stored["params_validation"], y["validation"], settings)
    arrays = {key: np.asarray(v, dtype=np.float32) for key, v in pca.arrays().items()}
    predicted = np.asarray(table.predict(names, ranges, network, arrays, stored["params_test"]))
    error = np.abs(predicted - y["test"])
    logger.info("%s: test set, error in T: largest %.2g %%, median over cosmologies of the largest %.2g %%", name,
                100 * error.max(), 100 * np.median(error.max(axis=1)))
    description = dict(
        kind="correction", model=name, parameters=names, ranges=ranges, species=list(species(name)),
        width=settings.width, depth=settings.depth, n_components=int(len(pca.scale)),
        test_max_error=float(error.max()), largest_correction=float(np.abs(y["test"]).max()),
        conventions=descriptions.conventions("correction"), provenance=descriptions.provenance(uses_class=True),
        config=config.model_dump(mode="json"))
    return network, {**arrays, "k": stored["k"], "z": stored["z"]}, description


def save(folder, network, arrays, description, overwrite_default=False):
    """Store a correction in the family folder, as `folder/<its name>`."""
    path = Path(folder) / description["model"]
    guard(path, overwrite_default)
    path.mkdir(parents=True, exist_ok=True)
    eqx.tree_serialise_leaves(path / "network.eqx", network)
    np.savez_compressed(path / "pca.npz", **arrays)
    descriptions.write(path, description)
