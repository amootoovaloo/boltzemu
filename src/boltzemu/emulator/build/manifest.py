"""A set's manifest and its final check against fresh CLASS runs. See the `emulator.build` package docstring."""

import json
from pathlib import Path

import numpy as np

from boltzemu.backends import class_runs
from boltzemu.constants import SET_BUILD
from boltzemu.emulator.build.runs import sobol
from boltzemu.emulator.build.training import growth_convention
from boltzemu.emulator.core.setconfig import MODEL_INPUTS
from boltzemu.log import get, progress

logger = get(__name__)


# the manifest and the final check

MANIFEST = "set.json"


def write_manifest(config, folder, check=None):
    """The set's manifest, folder/set.json: its configuration, every component (box, test error, data hash), the
    conventions, the final check and the provenance. A family whose set has one is used as a whole."""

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
    from boltzemu.background import massless_species  # noqa: PLC0415
    from boltzemu.neutrinos import masses_from_shares, minimum_sum  # noqa: PLC0415

    cases = []
    for model in config.models:
        priors = {p: config.priors[p] for p in MODEL_INPUTS[model]}
        for row in sobol(priors, n_per_model, seed):
            values = dict(zip(priors, row))
            # sums of masses too small for the normal hierarchy: three equal masses, what the base emulators learn
            light = 0 < values.get("m_nu", 0.0) < minimum_sum("normal") * 1.001
            cases.append((model, values, {"mass_split": "equal"} if light else {}))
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
    r"""The final check of a set against fresh CLASS runs of the full linear spectrum.

    The base emulators and their corrections are checked together, inside the prior, for every model and for
    combinations of the splits and lists with $N_\mathrm{eff}$, $T_\mathrm{ncdm}$ and dark energy. Returns
    `{label: largest error}`, the largest of all, and whether it is within `config.tolerance`.
    """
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
