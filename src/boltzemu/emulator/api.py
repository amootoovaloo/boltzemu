r"""`bp.emulator`: load emulators by name or path, describe them, and train power-spectrum emulators from arrays.

```python
bp.emulator.load("default")             # a set: .transfer, .corrections (families of networks)
bp.emulator.load("default/transfer")    # a family: Cosmology(..., transfer_function=...)
bp.emulator.load("my_runs/plin")        # one emulator: Cosmology(..., transfer_function=...) for a linear P(k)
bp.emulator.describe("default")         # what each emulator covers: kind, inputs, box, conventions
bp.emulator.train("linear_power", inputs={...}, k=k, z=z, values=p)
```

Names are looked up as `core.registry` describes: the package's sets, then the folders of `BOLTZEMU_EMULATORS`.
"""

from pathlib import Path

from boltzemu.backends.transfer.emulator import TransferEmulators
from boltzemu.emulator.core import description as descriptions
from boltzemu.emulator.core.registry import resolve
from boltzemu.emulator.power import PowerEmulator, train
from boltzemu.log import get

logger = get(__name__)

_FAMILIES = {"transfer": TransferEmulators}


class EmulatorSet:
    """A folder of emulators of several kinds: each sub-folder, loaded on access (`set.transfer`, `set["name"]`)."""

    def __init__(self, folder, outside_box="error"):
        self.folder = Path(folder).resolve()
        self.outside_box = outside_box
        self.names = sorted(path.name for path in self.folder.iterdir() if path.is_dir() and _holds_emulators(path))

    def __getitem__(self, name):
        if name not in self.names:
            raise KeyError(f"{self.folder} holds {self.names}, not {name!r}")
        return _load(self.folder / name, self.outside_box)

    def __getattr__(self, name):
        if name.startswith("_") or name in ("folder", "names", "outside_box"):
            raise AttributeError(name)
        try:
            return self[name]
        except KeyError as error:
            raise AttributeError(str(error)) from None

    def __repr__(self):
        return f"EmulatorSet({str(self.folder)!r}, {self.names})"


def _holds_emulators(folder):
    return (folder / descriptions.FILE).exists() or any(
        (child / descriptions.FILE).exists() for child in folder.iterdir() if child.is_dir()
    )


def _load(folder, outside_box="error"):
    folder = Path(folder)
    if (folder / descriptions.FILE).exists():
        kind = descriptions.read(folder)["kind"]
        if kind in _FAMILIES:
            return _FAMILIES[kind](folder, outside_box)
        return PowerEmulator.load(folder).with_outside_box(outside_box)
    kinds = {descriptions.read(child)["kind"] for child in folder.iterdir() if (child / descriptions.FILE).exists()}
    if len(kinds) == 1 and next(iter(kinds)) in _FAMILIES:
        return _FAMILIES[next(iter(kinds))](folder, outside_box)
    if kinds:
        raise ValueError(f"{folder} holds emulators of kinds {sorted(kinds)}: load them one at a time")
    return EmulatorSet(folder, outside_box)


def load(name, outside_box="error"):
    """An emulator, a family of them, or a set.

    Args:
        name: A name, looked up in the package's sets and in the folders of `BOLTZEMU_EMULATORS`
            (`core.registry`), or a path.
        outside_box: What a cosmology outside the training box gives: `"error"` (also inside `jit`) or `"nan"`, for
            samplers (`core.models.guard_box`).

    Returns:
        A `TransferEmulators` family, for `Cosmology(transfer_function=...)`; a
        `PowerEmulator`; or an `EmulatorSet` whose members are loaded on access.

    Examples:
        >>> import boltzemu as bp
        >>> transfer = bp.emulator.load("default/transfer", outside_box="nan")  # NaN outside the box, for samplers
        >>> cosmo = bp.Cosmology(
        ...     omega_cdm=0.12, omega_b=0.0224, h=0.67, n_s=0.965, sigma8=0.81, transfer_function=transfer
        ... )
        >>> print(f"{float(cosmo.linear_matter_power(0.1, 1.0)):.1f}")
        10496.1
    """
    folder = resolve(name)
    logger.debug("loading %s from %s (outside_box=%r)", name, folder, outside_box)
    return _load(folder, outside_box)


def describe(name):
    r"""What the emulators at a name or path cover.

    Args:
        name: A name or a path, as for `load`.

    Returns:
        `{relative path: {kind, model, parameters, ranges, conventions, provenance}}` for each emulator found, with,
        for a correction, its largest error over its test set and its largest value (`test_max_error`,
        `largest_correction`, both in $\ln T$) and its numbers of training, validation and test pairs (`sizes`).
    """
    root = resolve(name)
    folders = [root] if (root / descriptions.FILE).exists() else sorted(p.parent for p in root.rglob(descriptions.FILE))
    summary = {}
    for folder in folders:
        description = descriptions.read(folder)
        key = "." if folder == root else str(folder.relative_to(root))
        summary[key] = {
            field: description.get(field)
            for field in ("kind", "model", "parameters", "ranges", "conventions", "provenance")
        }
        if description["kind"] == "correction":
            summary[key].update(
                test_max_error=description.get("test_max_error"),
                largest_correction=description.get("largest_correction"),
                sizes=description.get("config", {}).get("sizes"),
            )
    return summary


__all__ = ["EmulatorSet", "PowerEmulator", "TransferEmulators", "describe", "load", "train"]
