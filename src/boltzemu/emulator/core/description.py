"""What a trained emulator says about itself: its description.json.

Every emulator is one folder holding its network, its compression where it has one, and description.json:

    format_version   of this layout (FORMAT_VERSION); later versions add fields, earlier ones still load
    kind             what it predicts: "transfer", "correction", "linear_power", "nonlinear_power"
    model            its name within a family ("lcdm", "nu", ... for boltzemu's own)
    parameters       its inputs, in order, named as Cosmology supplies them (core.inputs)
    ranges           the box it was trained on, per input
    conventions      the physical definitions it depends on (conventions(kind)); checked when it is loaded
    provenance       when and from what it was made: git commit, package versions, a note
    ...              what the kind needs besides (grids, network shape, the training configuration)

At run time only the description is read, never the set's configuration: the configuration is the recipe for the next
emulator, so changing it cannot affect one that exists.
"""

import datetime
import json
import math
import subprocess
from importlib import metadata
from pathlib import Path

from boltzemu.constants import CLASS, EMULATORS, PHYSICS

FORMAT_VERSION = 1
FILE = "description.json"
KINDS = ("transfer", "correction", "linear_power", "nonlinear_power")


def conventions(kind):
    """The definitions an emulator of this kind depends on, as they are now (boltzemu.constants). Emulators of
    P(k) trained by others record none unless they give them."""
    background = {
        "n_massive_nu": EMULATORS.n_massive_nu,
        "N_eff": PHYSICS.n_eff,
        "T_CMB": PHYSICS.t_cmb,
        "neutrino_temperature_ratio": PHYSICS.neutrino_temperature_ratio,
    }
    if kind in ("transfer", "correction"):
        return {**background, "class_k_norm": CLASS.k_norm}
    return {}


def _version(package):
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


def _commit():
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=Path(__file__).resolve().parent,
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def provenance(note=None, uses_class=False):
    """When and from what an emulator is made."""
    record = {
        "created": datetime.date.today().isoformat(),
        "commit": _commit(),
        "boltzemu": _version("boltzemu"),
        "jax": _version("jax"),
    }
    if uses_class:
        record["classy"] = _version("classy")
    if note:
        record["note"] = note
    return record


def read(folder):
    """The description of the emulator in folder (a FileNotFoundError if there is none)."""
    path = Path(folder) / FILE
    if not path.exists():
        raise FileNotFoundError(f"no emulator in {Path(folder)}: {FILE} is missing")
    description = json.loads(path.read_text())
    version = description.get("format_version")
    if version is None or version > FORMAT_VERSION:
        raise ValueError(f"{path} has format_version {version}; this boltzemu reads up to {FORMAT_VERSION}")
    return description


def write(folder, description):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / FILE).write_text(json.dumps({"format_version": FORMAT_VERSION, **description}, indent=2))


def _same(recorded, expected):
    """Numbers to 1e-12, strings exactly, dictionaries entry by entry."""
    if isinstance(expected, dict):
        return (
            isinstance(recorded, dict)
            and recorded.keys() == expected.keys()
            and all(_same(recorded[key], value) for key, value in expected.items())
        )
    if isinstance(expected, str) or isinstance(recorded, str):
        return recorded == expected
    return math.isclose(float(recorded), float(expected), rel_tol=1e-12)


def current_conventions(kind, recorded):
    """The conventions now, for the entries an emulator recorded: those of `conventions(kind)`, and the growth its
    bookkeeping removed (`emulator.build.growth_convention`) if it recorded one."""
    expected = conventions(kind)
    if "growth" in recorded:
        from boltzemu.emulator.build import growth_convention  # noqa: PLC0415

        expected = {**expected, **growth_convention()}
    return expected


def check_conventions(description, folder=None):
    """Refuse an emulator whose recorded conventions (the physical constants, the growth and the settings of the
    growth equation) differ from boltzemu's now."""
    recorded = description.get("conventions", {})
    expected = current_conventions(description["kind"], recorded)
    different = {
        name: (recorded[name], value)
        for name, value in expected.items()
        if name in recorded and not _same(recorded[name], value)
    }
    if different:
        listing = ", ".join(f"{name}: trained with {old}, now {new}" for name, (old, new) in different.items())
        where = f" in {folder}" if folder is not None else ""
        raise ValueError(
            f"the {description['kind']} emulator '{description.get('model')}'{where} was trained with "
            f"other conventions ({listing}); rebuild its set (boltzemu-emulator set build), or restore "
            "those values in boltzemu.constants"
        )
