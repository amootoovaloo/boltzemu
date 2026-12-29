"""Where emulators are found, and where new ones may be written.

A name is looked up in the sets shipped with the package (emulator/sets/), then in each folder of the
environment variable BOLTZEMU_EMULATORS (separated by os.pathsep); a path is used as it is. Names may have
several parts ("default/transfer", "my_runs/plin"). "default" stands for the default set, whichever it is
(paths.DEFAULT_SET).

New emulators are written to a path, or under a name: in the first folder of BOLTZEMU_EMULATORS if it is
set, otherwise in the package's sets. The shipped sets are never overwritten unless asked for
(overwrite_default=True), so training cannot replace the published networks by accident.
"""

import json
import os
from pathlib import Path

from boltzemu.emulator.core.paths import DEFAULT_SET, SETS, SHIPPED_SETS

ENVIRONMENT_VARIABLE = "BOLTZEMU_EMULATORS"


def roots():
    """The folders names are looked up in, in order."""
    extra = [Path(p) for p in os.environ.get(ENVIRONMENT_VARIABLE, "").split(os.pathsep) if p]
    return [SETS, *extra]


def _is_path(name):
    text = str(name)
    return isinstance(name, Path) or os.path.isabs(text) or text.startswith(".") or Path(text).exists()


def _without_alias(name):
    """The name with a leading "default" replaced by the name of the default set."""
    first, *rest = Path(name).parts
    return Path(DEFAULT_SET.name if first == "default" else first, *rest)


def resolve(name):
    """The folder of an emulator, a family of them or a set, from its name or path."""
    if _is_path(name):
        folder = Path(name)
        if folder.exists():
            return folder.resolve()
        raise FileNotFoundError(f"no emulator at {folder}")
    for root in roots():
        folder = root / _without_alias(name)
        if folder.exists():
            return folder.resolve()
    searched = ", ".join(str(root) for root in roots())
    raise FileNotFoundError(
        f"no emulator named '{name}' (searched {searched}; set {ENVIRONMENT_VARIABLE} to add folders, or give a path)"
    )


def destination(name, overwrite_default=False):
    """The folder to write an emulator (or a set) to, refusing the shipped sets unless asked."""
    if _is_path(name) or os.sep in str(name) and Path(str(name).split(os.sep)[0]).exists():
        folder = Path(name).resolve()
    else:
        extra = [p for p in os.environ.get(ENVIRONMENT_VARIABLE, "").split(os.pathsep) if p]
        folder = (Path(extra[0]) if extra else SETS).resolve() / _without_alias(name)
    guard(folder, overwrite_default)
    return folder


def _complete(folder):
    """Whether a set's build has ended: its manifest records the final check."""
    manifest = Path(folder) / "set.json"
    return manifest.exists() and json.loads(manifest.read_text()).get("check") is not None


def guard(folder, overwrite_default=False):
    """Refuse to write into a shipped set unless overwrite_default. A set is protected once its build is complete
    (once its final check is recorded), so that a build can be resumed."""
    folder = Path(folder).resolve()
    shipped = [s.resolve() for s in SHIPPED_SETS if _complete(s)]
    if not overwrite_default and any(folder == s or s in folder.parents for s in shipped):
        raise PermissionError(
            f"{folder} is in a shipped set; write the new networks to another set "
            "(a name or a path), or pass overwrite_default=True (--overwrite-default) to replace "
            "the published ones"
        )
