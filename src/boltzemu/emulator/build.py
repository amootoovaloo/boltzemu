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
  \ln T_\mathrm{reference}$ of a pair of CLASS runs (`emulator.transfer.corrections`).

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

from boltzemu.constants import EMULATORS
from boltzemu.emulator.core.config import ClassDataConfig
from boltzemu.emulator.core.paths import DATA
from boltzemu.emulator.core.setconfig import MODEL_INPUTS
from boltzemu.emulator.transfer import data as transfer_data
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


def _class_data_config(config, model):
    """The old-style settings `transfer.data.class_transfer` reads, from the set's configuration."""
    g = config.grids
    return ClassDataConfig(model=model, k_min=g.k_min, k_max=g.k_max, n_k=g.n_k, z_max=g.z_max, n_z=g.n_z, n_s=g.n_s,
                           sizes=config.models[model].sizes, seeds=config.seeds, workers=config.workers)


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
    old = _class_data_config(config, model)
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
            rows = params[start:start + chunk]
            runs = pool.map(partial(transfer_data.class_transfer, old), rows, chunksize=4)
            label = f"{config.name} {model} {split}: CLASS runs {start + 1}-{start + len(rows)} of {n}"
            transfer = np.array(list(progress(runs, label, total=len(rows), logger=logger)))
            np.savez(part, ln_t=np.log(transfer).astype(np.float32), data_hash=data_hash)
    ln_t = np.concatenate([np.load(part)["ln_t"] for part in parts])
    np.savez(path, params=params, k=k, z=z, ln_t=ln_t, parameters=np.array(MODEL_INPUTS[model]),
             species=np.array(species(model)), data_hash=data_hash)
    for part in parts:
        part.unlink()
    logger.info("%s %s: %d CLASS runs -> %s", model, split, n, path)
    return path


def generate_all_model_data(config):
    """Every split of every base emulator of the set, the smallest models first."""
    for model in sorted(config.models, key=lambda m: config.models[m].sizes[0]):
        for split in SPLITS:
            generate_model_data(config, model, split)
