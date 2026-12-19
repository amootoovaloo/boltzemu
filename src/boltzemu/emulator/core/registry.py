"""Where emulators are found, and where new ones may be written.

A name is looked up in the sets shipped with the package (emulator/sets/), then in each folder of the
environment variable BOLTZEMU_EMULATORS (separated by os.pathsep); a path is used as it is. Names may have
several parts ("default/transfer", "my_runs/plin").

New emulators are written to a path, or under a name: in the first folder of BOLTZEMU_EMULATORS if it is
set, otherwise in the package's sets. The shipped default set is never overwritten unless asked for
(overwrite_default=True), so training cannot replace the published networks by accident.
"""

import os
from pathlib import Path

from boltzemu.emulator.core.paths import DEFAULT_SET, SETS

ENVIRONMENT_VARIABLE = "BOLTZEMU_EMULATORS"


def roots():
    """The folders names are looked up in, in order."""
    extra = [Path(p) for p in os.environ.get(ENVIRONMENT_VARIABLE, "").split(os.pathsep) if p]
    return [SETS, *extra]


def _is_path(name):
    text = str(name)
    return isinstance(name, Path) or os.path.isabs(text) or text.startswith(".") or Path(text).exists()


def resolve(name):
    """The folder of an emulator, a family of them or a set, from its name or path."""
    if _is_path(name):
        folder = Path(name)
        if folder.exists():
            return folder.resolve()
        raise FileNotFoundError(f"no emulator at {folder}")
    for root in roots():
        if (root / name).exists():
            return (root / name).resolve()
    searched = ", ".join(str(root) for root in roots())
    raise FileNotFoundError(f"no emulator named '{name}' (searched {searched}; set {ENVIRONMENT_VARIABLE} to add "
                            "folders, or give a path)")


def destination(name, overwrite_default=False):
    """The folder to write an emulator (or a set) to, refusing the shipped default set unless asked."""
    if _is_path(name) or os.sep in str(name) and Path(str(name).split(os.sep)[0]).exists():
        folder = Path(name).resolve()
    else:
        extra = [p for p in os.environ.get(ENVIRONMENT_VARIABLE, "").split(os.pathsep) if p]
        folder = (Path(extra[0]) if extra else SETS).resolve() / name
    guard(folder, overwrite_default)
    return folder


def guard(folder, overwrite_default=False):
    """Refuse to write into the shipped default set unless overwrite_default."""
    folder = Path(folder).resolve()
    default = DEFAULT_SET.resolve()
    if not overwrite_default and (folder == default or default in folder.parents):
        raise PermissionError(f"{folder} is in the shipped default set; write the new networks to another set "
                              "(a name or a path), or pass overwrite_default=True (--overwrite-default) to replace "
                              "the published ones")
