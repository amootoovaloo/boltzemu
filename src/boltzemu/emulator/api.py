"""bp.emulator: load emulators by name or path, describe them, train power-spectrum emulators from arrays.

    bp.emulator.load("default")                 # a set: .transfer, .growth (families of networks)
    bp.emulator.load("default/transfer")        # a family: Cosmology(..., transfer=...)
    bp.emulator.load("my_runs/plin")            # one emulator: Cosmology(..., transfer=...) for a linear P(k)
    bp.emulator.describe("default")             # what each emulator covers: kind, inputs, box, conventions
    bp.emulator.train("linear_power", inputs={...}, k=k, z=z, values=p)

Names are looked up as core.registry describes (the package's sets, then BOLTZEMU_EMULATORS).
"""

from pathlib import Path

from boltzemu.backends.growth.pinn import GrowthNetworks
from boltzemu.backends.transfer.emulator import TransferEmulators
from boltzemu.emulator.core import description as descriptions
from boltzemu.emulator.core.registry import resolve
from boltzemu.emulator.power import PowerEmulator, train

_FAMILIES = {"transfer": TransferEmulators, "growth": GrowthNetworks}


class EmulatorSet:
    """A folder of emulators of several kinds: each sub-folder, loaded on access (set.transfer, set["name"])."""

    def __init__(self, folder):
        self.folder = Path(folder).resolve()
        self.names = sorted(path.name for path in self.folder.iterdir() if path.is_dir() and _holds_emulators(path))

    def __getitem__(self, name):
        if name not in self.names:
            raise KeyError(f"{self.folder} holds {self.names}, not {name!r}")
        return _load(self.folder / name)

    def __getattr__(self, name):
        if name.startswith("_") or name in ("folder", "names"):
            raise AttributeError(name)
        try:
            return self[name]
        except KeyError as error:
            raise AttributeError(str(error)) from None

    def __repr__(self):
        return f"EmulatorSet({str(self.folder)!r}, {self.names})"


def _holds_emulators(folder):
    return (folder / descriptions.FILE).exists() or any((child / descriptions.FILE).exists()
                                                        for child in folder.iterdir() if child.is_dir())


def _load(folder):
    folder = Path(folder)
    if (folder / descriptions.FILE).exists():
        kind = descriptions.read(folder)["kind"]
        return _FAMILIES[kind](folder) if kind in _FAMILIES else PowerEmulator.load(folder)
    kinds = {descriptions.read(child)["kind"] for child in folder.iterdir() if (child / descriptions.FILE).exists()}
    if len(kinds) == 1 and next(iter(kinds)) in _FAMILIES:
        return _FAMILIES[next(iter(kinds))](folder)
    if kinds:
        raise ValueError(f"{folder} holds emulators of kinds {sorted(kinds)}: load them one at a time")
    return EmulatorSet(folder)


def load(name):
    """An emulator, a family of them (transfer or growth) or a set, by name or path."""
    return _load(resolve(name))


def describe(name):
    """What the emulators at a name or path cover: {relative path: {kind, model, parameters, ranges,
    conventions, provenance}}."""
    root = resolve(name)
    folders = [root] if (root / descriptions.FILE).exists() else sorted(p.parent for p in root.rglob(descriptions.FILE))
    summary = {}
    for folder in folders:
        description = descriptions.read(folder)
        key = "." if folder == root else str(folder.relative_to(root))
        summary[key] = {field: description.get(field) for field in
                        ("kind", "model", "parameters", "ranges", "conventions", "provenance")}
    return summary


__all__ = ["EmulatorSet", "GrowthNetworks", "PowerEmulator", "TransferEmulators", "describe", "load", "train"]
