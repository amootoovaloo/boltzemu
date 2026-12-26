r"""The configuration of an emulator set: everything a set is built from, in one TOML file.

A set is configured, built and used as a whole (`boltzemu.emulator.build`). Its configuration holds only what the
user chooses:

- the box: the prior of every input (`priors`), widened by `widen` of its width on each side into the training box,
  as the emulators are least accurate at the edges of what they were trained on;
- the models (`lcdm`, `nu`, `nu_w`, `nu_w0wa`) with the sizes of their training, validation and test sets and their
  networks;
- the conventions: the CLASS grids, $n_s$ of the runs, the random seeds, the growth that the emulators' bookkeeping
  removes from $\ln T$ (CCL's, the only one boltzemu has).

The corrections are not chosen: every model gets every correction its physics needs (`corrections`), on the same box.

```toml
name = "wide"

[priors]
omega_cdm = [0.08, 0.16]
m_nu = [0.06, 1.0]

[models.nu]
sizes = [4096, 512, 512]
```

Every value has a default, that of the shipped set (`configs/default.toml`); a file changes some of them.
"""

import hashlib
import json
import tomllib
from pathlib import Path
from typing import Literal

from pydantic import Field, PositiveFloat, PositiveInt, model_validator

from boltzemu.constants import PHYSICS
from boltzemu.emulator.core.config import EmulatorConfig, Settings
from boltzemu.neutrinos import minimum_sum

Model = Literal["lcdm", "nu", "nu_w", "nu_w0wa"]
MODEL_INPUTS = {
    "lcdm": ("omega_cdm", "omega_b", "h"),
    "nu": ("omega_cdm", "omega_b", "h", "m_nu"),
    "nu_w": ("omega_cdm", "omega_b", "h", "m_nu", "w0"),
    "nu_w0wa": ("omega_cdm", "omega_b", "h", "m_nu", "w0", "wa"),
}
_BASE = ("omega_cdm", "omega_b", "h")
# the corrections, their inputs (CCL's names where CCL has the parameter) and the models that need them
CORRECTION_INPUTS = {
    "neff": (*_BASE, "Neff"),                                         # N_eff without massive neutrinos
    "neff_nu": (*_BASE, "m_nu", "Neff", "T_ncdm"),                    # N_eff and T_ncdm with three equal masses
    "normal": (*_BASE, "m_nu"),
    "inverted": (*_BASE, "m_nu"),
    "single": (*_BASE, "m_nu"),
    "masses": (*_BASE, "m_nu", "lightest_share", "middle_share"),     # any three masses (neutrinos.mass_shares)
    "two_masses": (*_BASE, "m_nu", "middle_share"),                   # two massive species and one massless
}
NEUTRINO_CORRECTIONS = ("neff_nu", "normal", "inverted", "single", "masses", "two_masses")
SHARES = ("lightest_share", "middle_share")

DEFAULT_PRIORS = {
    "omega_cdm": (0.10, 0.14),
    "omega_b": (0.020, 0.025),
    "h": (0.60, 0.80),
    "m_nu": (0.06, 0.50),            # sum of the neutrino masses, eV
    "w0": (-1.30, -0.70),            # w(a) = w0 + wa (1 - a)
    "wa": (-1.50, 0.30),             # w0 + wa < 0 over the box: no dark energy behaving as matter early on
    "Neff": (2.0, 4.5),
    "T_ncdm": (0.69, 0.74),          # in units of T_CMB; CCL's default 0.71611 and boltzemu's 0.71637 inside
}
DEFAULT_MODELS = {
    "lcdm": {"sizes": (1024, 256, 256)},
    "nu": {"sizes": (4096, 512, 512)},
    "nu_w": {"sizes": (8192, 1024, 1024)},
    "nu_w0wa": {"sizes": (16384, 2048, 2048), "width": 256},
}
DEFAULT_CORRECTION_SIZES = {
    "neff": (1024, 256, 256), "neff_nu": (3072, 384, 384), "normal": (512, 128, 128), "inverted": (512, 128, 128),
    "single": (512, 128, 128), "masses": (2048, 256, 256), "two_masses": (512, 128, 128),
}


class ModelConfig(Settings):
    """One base emulator: its CLASS sets and its network."""

    sizes: tuple[PositiveInt, PositiveInt, PositiveInt] = (1024, 256, 256)
    width: PositiveInt = 128
    depth: PositiveInt = 3


class GridConfig(Settings):
    """The grids of the CLASS runs."""

    k_min: PositiveFloat = 1e-5             # 1/Mpc: covers the sigma8 integral
    k_max: PositiveFloat = 50.0
    n_k: PositiveInt = 1000                 # log-spaced
    z_max: float = Field(10.0, gt=0)
    n_z: int = Field(51, ge=2)              # base emulators: redshifts 0 to z_max in equal steps
    n_z_corrections: int = Field(21, ge=2)  # corrections: they change slowly with redshift
    n_s: PositiveFloat = 0.965              # n_s of the runs (T(k) does not depend on it)


class SetConfig(Settings):
    """An emulator set: the box, the models, the conventions (module docstring)."""

    name: str = "default"
    priors: dict[str, tuple[float, float]] = Field(default_factory=lambda: dict(DEFAULT_PRIORS))
    widen: float = Field(0.1, ge=0)
    models: dict[Model, ModelConfig] = Field(
        default_factory=lambda: {name: ModelConfig(**value) for name, value in DEFAULT_MODELS.items()})
    grids: GridConfig = GridConfig()
    growth: Literal["ccl"] = "ccl"          # the growth the emulators' bookkeeping removes: CCL's, the only one
    seeds: tuple[int, int, int] = (1, 2, 3)
    correction_seeds: tuple[int, int, int] = (11, 12, 13)
    correction_sizes: dict[str, tuple[PositiveInt, PositiveInt, PositiveInt]] = Field(
        default_factory=lambda: dict(DEFAULT_CORRECTION_SIZES))
    emulator: EmulatorConfig = EmulatorConfig()                       # the base emulators' training
    correction_emulator: EmulatorConfig = EmulatorConfig(pca_tolerance=5e-5)
    tolerance: PositiveFloat = 1e-3         # the final check: largest |P_emulated / P_CLASS - 1| a set may have
    workers: PositiveInt = 24               # CLASS runs in parallel

    @model_validator(mode="after")
    def _check(self):
        priors = {**DEFAULT_PRIORS, **self.priors}
        for name, (low, high) in priors.items():
            if low >= high:
                raise ValueError(f"the prior of {name} is empty: [{low}, {high}]")
        object.__setattr__(self, "priors", priors)
        missing = set(DEFAULT_CORRECTION_SIZES) - set(self.correction_sizes)
        if missing:
            object.__setattr__(self, "correction_sizes", {**DEFAULT_CORRECTION_SIZES, **self.correction_sizes})
        if self.grids.k_min >= self.grids.k_max:
            raise ValueError("k_min must be below k_max")
        return self

    # ---------------------------------------------------------------------------------------------------------

    def range_of(self, name):
        """The training range of an input: its prior widened by `widen` of its width on each side."""
        low, high = self.priors[name]
        margin = self.widen * (high - low)
        return (round(low - margin, 10), round(high + margin, 10))

    def model_ranges(self, model):
        return {name: self.range_of(name) for name in MODEL_INPUTS[model]}

    def corrections(self):
        """Every correction the set's models need, in a fixed order: N_eff without massive neutrinos for "lcdm";
        for the models with them, N_eff and T_ncdm, the hierarchies, the single species and lists of masses."""
        needed = []
        if "lcdm" in self.models:
            needed.append("neff")
        if any(model != "lcdm" for model in self.models):
            needed.extend(NEUTRINO_CORRECTIONS)
        return needed

    def correction_ranges(self, name):
        """The training box of a correction: the set's ranges; under a hierarchy the sum starts just above the
        smallest one its splittings allow; the shares of a list of masses cover [0, 1]."""
        ranges = {}
        for p in CORRECTION_INPUTS[name]:
            if p in SHARES:
                ranges[p] = (0.0, 1.0)
            else:
                ranges[p] = self.range_of(p)
        if name in ("normal", "inverted"):
            smallest = minimum_sum(name) * (1 + 1e-3)
            ranges["m_nu"] = (max(ranges["m_nu"][0], round(smallest, 4)), ranges["m_nu"][1])
        return ranges

    def hash_of(self, *parts):
        """A short hash of some fields of the configuration, by name: what a piece of data was made with."""
        values = {part: self.model_dump(mode="json").get(part) for part in parts}
        return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()[:12]

    def model_data_hash(self, model):
        """What the CLASS runs of a base emulator depend on."""
        recipe = dict(ranges=self.model_ranges(model), sizes=self.models[model].sizes, seeds=self.seeds,
                      grids=self.grids.model_dump(mode="json"), reference=reference())
        return hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()[:12]

    def correction_data_hash(self, name):
        """What the pairs of CLASS runs of a correction depend on."""
        recipe = dict(ranges=self.correction_ranges(name), sizes=self.correction_sizes[name],
                      seeds=self.correction_seeds, grids=self.grids.model_dump(mode="json"), reference=reference())
        return hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()[:12]


def reference():
    """The universe the base emulators learn: three equal masses (with massive neutrinos), N_eff = 3.044, the
    neutrino temperature derived from it, T_CMB = 2.7255 K."""
    return {"n_massive_nu": 3, "mass_split": "equal", "Neff": PHYSICS.n_eff,
            "T_ncdm": PHYSICS.neutrino_temperature_ratio, "T_CMB": PHYSICS.t_cmb}


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "default.toml"


def load_set_config(path=None, **overrides):
    """A validated set configuration from a TOML file (the shipped default's when None) and keyword overrides."""
    values = tomllib.loads(Path(path or DEFAULT_CONFIG).read_text())
    values.update(overrides)
    return SetConfig.model_validate(values)
