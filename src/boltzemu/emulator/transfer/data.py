"""Training data for the emulators: CLASS runs over each emulator's training box, on a (z, k) grid.

One emulator per model of priors.EMULATOR_MODELS: "lcdm" (omega_cdm, omega_b, h), "nu" (+ the sum of
the neutrino masses, EMULATOR_N_MASSIVE_NU degenerate species), "nu_w" (+ a constant w0) and "nu_w0wa"
(+ w0 and wa). Each cosmology is a point of a scrambled Sobol design over priors.EMULATOR_RANGES.
CLASS gives the linear P(k, z) on the (z, k) grid of config.ClassDataConfig (51 redshifts from 0 to 10
times 1000 log-spaced k by default): with massive neutrinos, for cold dark matter and baryons ("cb",
the spectrum sigma8_cb normalises) and for all matter ("total"); without them, the matter spectrum.
For each, the effective transfer function is

    T(k, z) = sqrt( [P(k, z) / k^n_s] / [P(k_norm, 0) / k_norm^n_s] ),

and the emulator's target is

    y(k, z) = ln[ T(k, z) / T_EH(k) ] - ln[ D(z) / D(0) ],

with Eisenstein-Hu (1998) for the same omega_cdm and omega_b, and D from the growth equation with the
full background of that cosmology (radiation, massive neutrinos, w). y is small and smooth: the
correction to Eisenstein-Hu, the neutrino suppression of small scales, and CLASS's growth near the
horizon.

Only y is stored (float32, data/<model>/class_transfer_<name>.npz, with the parameters and the grids):
T follows from it exactly, T = T_EH exp(y) D(z) / D(0) (load(..., transfer=True)).
"""

import os
import warnings
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import qmc

from boltzemu.backends import class_runs
from boltzemu.backends.growth.ode import growth_of_a
from boltzemu.backends.transfer.eisenstein_hu import transfer_of_k
from boltzemu.background import Expansion, radiation_density
from boltzemu.constants import BASELINE_BATCH, CLASS_K_NORM, CLASS_RUNS_PER_CHUNK, EMULATOR_N_MASSIVE_NU
from boltzemu.emulator.core.config import ClassDataConfig
from boltzemu.emulator.core.paths import DATA
from boltzemu.emulator.core.priors import EMULATOR_MODELS, EMULATOR_RANGES
from boltzemu.log import get, progress

logger = get(__name__)


def k_grid(config=ClassDataConfig()):
    return np.logspace(np.log10(config.k_min), np.log10(config.k_max), config.n_k)


def z_grid(config=ClassDataConfig()):
    return np.linspace(0.0, config.z_max, config.n_z)


def design(model, n, seed):
    """n points of a scrambled Sobol sequence, scaled to the model's training box. Shape (n, n_inputs)."""
    names = EMULATOR_MODELS[model]
    unit = qmc.Sobol(d=len(names), scramble=True, seed=seed).random(n)
    lo = np.array([EMULATOR_RANGES[p][0] for p in names])
    hi = np.array([EMULATOR_RANGES[p][1] for p in names])
    return lo + unit * (hi - lo)


def species(model):
    """The spectra an emulator covers: with massive neutrinos, cold dark matter and baryons ("cb") and
    all matter ("total"); without them the two are the same spectrum."""
    return ("cb", "total") if "m_nu" in EMULATOR_MODELS[model] else ("cb",)


def class_options(model, params):
    """Keyword arguments for class_runs.settings / class_runs.run from one row of the design (n_s aside)."""
    values = dict(zip(EMULATOR_MODELS[model], params))
    options = dict(omega_cdm=values["omega_cdm"], omega_b=values["omega_b"], h=values["h"])
    if "m_nu" in values:
        options.update(m_nu=values["m_nu"], n_massive=EMULATOR_N_MASSIVE_NU)
    options.update({name: values[name] for name in ("w0", "wa") if name in values})
    return options


def class_transfer(config, params):
    """T(k, z) on (z_grid(config), k_grid(config)) for one cosmology, for each species of the model,
    each normalised to its own P(k_norm, 0). Shape (n_species, n_z, n_k)."""
    from classy import Class  # noqa: PLC0415 (optional dependency, imported once OMP_NUM_THREADS is set)

    options = class_options(config.model, params)
    s = class_runs.settings(**options, n_s=config.n_s)
    s["z_max_pk"] = config.z_max
    c = Class()
    c.set(s)
    c.compute()
    k, z = k_grid(config), z_grid(config)
    total, cdm_baryons = (np.asarray(p).reshape(len(z), len(k))           # rows: z
                          for p in c.get_pk_arrays(k, z, len(k), len(z), False))
    massive = options.get("n_massive", 0) > 0                               # without them CLASS has only P_m
    spectra = {"cb": cdm_baryons if massive else total, "total": total}
    result = []
    for name in species(config.model):
        norm = class_runs.linear_power(c, CLASS_K_NORM, 0.0, cb=massive and name == "cb")[0] / CLASS_K_NORM**config.n_s
        result.append(np.sqrt(spectra[name] / k**config.n_s / norm))
    c.struct_cleanup()
    return np.array(result)


def baseline(model, k, z, params):
    """ln[T_EH(k)] + ln[D(z) / D(0)] for each cosmology, the part of ln T that y leaves out (D: growth of
    cold dark matter and baryons, the same for every species). Shape (n, n_z, n_k)."""
    options = [class_options(model, row) for row in params]
    n_massive = options[0].get("n_massive", 0)

    def column(name, default):
        return jnp.array([o.get(name, default) for o in options])

    omega_cdm, omega_b, h = column("omega_cdm", 0.0), column("omega_b", 0.0), column("h", 0.0)
    m_nu, w0, wa = column("m_nu", 0.0), column("w0", -1.0), column("wa", 0.0)
    k, z = jnp.asarray(k), jnp.asarray(z)

    def one(omega_cdm, omega_b, h, m_nu, w0, wa):
        expansion = Expansion(omega_cb=(omega_cdm + omega_b) / h**2, omega_r=radiation_density(h, n_massive), h=h,
                              m_nu=m_nu, w0=w0, wa=wa, n_massive=n_massive)
        d = growth_of_a(1 / (1 + z), None, None, expansion)
        return jnp.log(transfer_of_k(k, omega_cdm, omega_b))[None, :] + jnp.log(d / d[0])[:, None]

    batched = jax.jit(jax.vmap(one))
    return np.concatenate([np.asarray(batched(*(v[i:i + BASELINE_BATCH] for v in (omega_cdm, omega_b, h, m_nu, w0,
                                                                                 wa))))
                           for i in range(0, len(options), BASELINE_BATCH)])


def target(model, k, z, transfer, params):
    """y(k, z) = ln[T / T_EH] - ln[D(z) / D(0)] for each cosmology and species. Shape (n, n_species, n_z, n_k)."""
    return np.log(transfer) - baseline(model, k, z, params)[:, None]


def generate(config, name):
    """Run CLASS for one set ("train", "validation" or "test") of config.model and save
    data/<model>/class_transfer_<name>.npz."""
    index = ("train", "validation", "test").index(name)
    model, n, seed = config.model, config.sizes[index], config.seeds[index]
    params = design(model, n, seed)
    k, z = k_grid(config), z_grid(config)
    y = np.empty((n, len(species(model)), len(z), len(k)), dtype=np.float32)
    chunk = CLASS_RUNS_PER_CHUNK                    # CLASS runs between two growth integrations, to bound memory
    with ProcessPoolExecutor(max_workers=config.workers, initializer=_one_thread) as pool:
        for start in range(0, n, chunk):
            rows = params[start:start + chunk]
            runs = pool.map(partial(class_transfer, config), rows, chunksize=4)
            label = f"{model} {name}: CLASS runs" + (f" {start + 1}-{start + len(rows)} of {n}" if n > chunk else "")
            transfer = np.array(list(progress(runs, label, total=len(rows), logger=logger)))
            y[start:start + chunk] = target(model, k, z, transfer, rows)
    folder = DATA / model
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"class_transfer_{name}.npz"
    save(path, model, params, k, z, y)
    return path


def _one_thread():
    """Worker set-up: one thread per CLASS run (the pool runs them in parallel), no deprecation noise."""
    os.environ["OMP_NUM_THREADS"] = "1"
    warnings.filterwarnings("ignore", category=FutureWarning)


def save(path, model, params, k, z, y):
    np.savez(path, params=params, k=k, z=z, y=y.astype(np.float32), parameters=np.array(EMULATOR_MODELS[model]),
             species=np.array(species(model)))


def load(model, name, transfer=False, rows=None):
    """One CLASS set: params (n, n_inputs), k, z, y (n, n_species, n_z, n_k), the parameter and species
    names; with transfer=True, also CLASS's T(k, z) for each species, rebuilt from y (one growth integration
    per cosmology). rows (a slice or indices) keeps only some cosmologies."""
    stored = dict(np.load(DATA / model / f"class_transfer_{name}.npz"))
    if rows is not None:
        stored["params"], stored["y"] = stored["params"][rows], stored["y"][rows]
    stored["y"] = stored["y"].astype(float)
    if transfer:
        stored["transfer"] = np.exp(stored["y"] + baseline(model, stored["k"], stored["z"], stored["params"])[:, None])
    return stored
