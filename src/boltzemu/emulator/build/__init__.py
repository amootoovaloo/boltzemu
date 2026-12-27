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
  $(z, k)$ grid, with

    $$
    T = \sqrt{\frac{P(k, z)/k^{n_s}}{P(k_\mathrm{norm}, 0)/k_\mathrm{norm}^{n_s}}};
    $$

- `corrections/<name>/<split>.npz`: for each point of a correction's box, $\ln T_\mathrm{extended} -
  \ln T_\mathrm{reference}$ of a pair of CLASS runs, the reference being three equal masses, $N_\mathrm{eff} = 3.044$
  and the default neutrino temperature (`pair_options`).

Every file records the hash of what it was made with (`SetConfig.model_data_hash`, `correction_data_hash`): resuming
keeps only data made with the same recipe, and CLASS runs are saved by chunks, so that a build that stops loses at
most one chunk. The growth convention is applied when training, never stored: a change to it means retraining, not
new CLASS runs.
"""

from boltzemu.constants import SET_BUILD
from boltzemu.emulator.build.manifest import (  # noqa: F401
    MANIFEST,
    check,
    read_manifest,
    write_manifest,
)
from boltzemu.emulator.build.runs import (  # noqa: F401
    SPLITS,
    _valid,
    class_ln_transfer,
    correction_data_path,
    correction_design,
    correction_species,
    data_folder,
    effective_species,
    generate_all_correction_data,
    generate_all_model_data,
    generate_correction_data,
    generate_model_data,
    grids,
    load_model_data,
    model_data_path,
    model_options,
    pair_options,
    sobol,
    species,
)
from boltzemu.emulator.build.training import (  # noqa: F401
    correction_growth,
    correction_targets,
    growth_convention,
    model_baseline,
    model_targets,
    set_folder,
    train_correction,
    train_model,
)
from boltzemu.log import get

logger = get(__name__)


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
