r"""The configuration of an emulator set: everything a set is built from, in one TOML file.

A set is configured, built and used as a whole (`boltzemu.emulator.build`). Its configuration holds only what the
user chooses:

- the box: the prior of every input (`priors`), widened by `widen` of its width on each side into the training box,
  as the emulators are least accurate at the edges of what they were trained on;
- the models (`lcdm`, `nu`, `nu_w`, `nu_w0wa`) with the sizes of their training, validation and test sets and their
  networks;
- the inputs whose points are spread uniformly in their logarithm (`log_sampled`; none by default): over a wide range of
  $\omega_\mathrm{cdm}$ this puts more of them at its low end, where the baryons leave the strongest imprint;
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

Every value has a default, that of the default set, read from its configuration (`configs/narrowprior.toml`), the one
place these numbers are written; a file changes some of them.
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
    "neff": (*_BASE, "Neff"),  # N_eff without massive neutrinos
    # N_eff and T_ncdm with three equal masses, through the massless species N_rel = N_eff - 3 (T_ncdm / T_0)^4: CCL's
    # rule N_rel >= 0 makes the valid (N_eff, T_ncdm) a wedge, and (N_rel, T_ncdm) a box
    "neff_nu": (*_BASE, "m_nu", "N_rel", "T_ncdm"),
    # one massive species with N_eff and T_ncdm, N_rel = N_eff - (T_ncdm / T_0)^4: one correction, not a sum of two
    "neff_single": (*_BASE, "m_nu", "N_rel", "T_ncdm"),
    "normal": (*_BASE, "m_nu"),
    "inverted": (*_BASE, "m_nu"),
    "single": (*_BASE, "m_nu"),
    "masses": (*_BASE, "m_nu", "lightest_share", "middle_share"),  # any three masses (neutrinos.mass_shares)
    "two_masses": (*_BASE, "m_nu", "middle_share"),  # two massive species and one massless
    # two massive species with N_eff and T_ncdm, N_rel = N_eff - 2 (T_ncdm / T_0)^4: as neff_single
    "neff_two_masses": (*_BASE, "m_nu", "middle_share", "N_rel", "T_ncdm"),
}
NEUTRINO_CORRECTIONS = (
    "neff_nu",
    "normal",
    "inverted",
    "single",
    "neff_single",
    "masses",
    "two_masses",
    "neff_two_masses",
)
MASSIVE_SPECIES = {"neff_nu": 3, "neff_single": 1, "neff_two_masses": 2}  # of the corrections whose input is N_rel
SHARES = ("lightest_share", "middle_share")

# inputs that cannot be negative: a widened prior stops at zero
NON_NEGATIVE = ("omega_cdm", "omega_b", "h", "m_nu", "Neff", "T_ncdm")
DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "narrowprior.toml"
# the defaults of every set are the shipped set's, read from its configuration: one source for every number
_DEFAULTS = tomllib.loads(DEFAULT_CONFIG.read_text())


def default_priors():
    """The shipped set's priors, {input: (low, high)}."""
    return {name: tuple(bounds) for name, bounds in _DEFAULTS["priors"].items()}


def _default_models():
    return {name: dict(values, sizes=tuple(values["sizes"])) for name, values in _DEFAULTS["models"].items()}


def _default_correction_sizes():
    return {name: tuple(sizes) for name, sizes in _DEFAULTS["correction_sizes"].items()}


class ModelConfig(Settings):
    """One base emulator: its CLASS sets and its network."""

    sizes: tuple[PositiveInt, PositiveInt, PositiveInt] = (1024, 256, 256)
    width: PositiveInt = 128
    depth: PositiveInt = 3


class GridConfig(Settings):
    """The grids of the CLASS runs."""

    k_min: PositiveFloat = 1e-5  # 1/Mpc: covers the sigma8 integral
    k_max: PositiveFloat = 50.0
    n_k: PositiveInt = 1000  # log-spaced
    z_max: float = Field(10.0, gt=0)
    n_z: int = Field(51, ge=2)  # base emulators: redshifts 0 to z_max in equal steps
    n_z_corrections: int = Field(21, ge=2)  # corrections: they change slowly with redshift
    n_s: PositiveFloat = 0.965  # n_s of the runs (T(k) does not depend on it)


class SetConfig(Settings):
    """An emulator set: the box, the models, the conventions (module docstring)."""

    name: str = "narrowprior"
    priors: dict[str, tuple[float, float]] = Field(default_factory=default_priors)
    widen: float = Field(0.1, ge=0)
    log_sampled: tuple[str, ...] = ()  # inputs sampled uniformly in their logarithm
    models: dict[Model, ModelConfig] = Field(
        default_factory=lambda: {name: ModelConfig(**value) for name, value in _default_models().items()}
    )
    grids: GridConfig = GridConfig()
    growth: Literal["ccl"] = "ccl"  # the growth the emulators' bookkeeping removes: CCL's, the only one
    seeds: tuple[int, int, int] = (1, 2, 3)
    correction_seeds: tuple[int, int, int] = (11, 12, 13)
    correction_sizes: dict[str, tuple[PositiveInt, PositiveInt, PositiveInt]] = Field(
        default_factory=_default_correction_sizes
    )
    emulator: EmulatorConfig = EmulatorConfig()  # the base emulators' training
    correction_emulator: EmulatorConfig = EmulatorConfig(pca_tolerance=5e-5)
    tolerance: PositiveFloat = 5e-3  # the final check: largest |P / P_CLASS - 1| inside the prior
    workers: PositiveInt = 24  # CLASS runs in parallel

    @model_validator(mode="after")
    def _check(self):
        priors = {**default_priors(), **self.priors}
        for name, (low, high) in priors.items():
            if low >= high:
                raise ValueError(f"the prior of {name} is empty: [{low}, {high}]")
        object.__setattr__(self, "priors", priors)
        for name in self.log_sampled:
            if name not in priors:
                raise ValueError(f"log_sampled: {name} is not an input with a prior ({', '.join(priors)})")
            if self.range_of(name)[0] <= 0:
                raise ValueError(f"log_sampled: the training range of {name} reaches zero")
        defaults = _default_correction_sizes()
        if set(defaults) - set(self.correction_sizes):
            object.__setattr__(self, "correction_sizes", {**defaults, **self.correction_sizes})
        if self.grids.k_min >= self.grids.k_max:
            raise ValueError("k_min must be below k_max")
        return self

    # ---------------------------------------------------------------------------------------------------------

    def range_of(self, name):
        """The training range of an input: its prior widened by `widen` of its width on each side, stopping at zero for
        an input that cannot be negative."""
        low, high = self.priors[name]
        margin = self.widen * (high - low)
        low = low - margin
        if name in NON_NEGATIVE:
            low = max(low, 0.0)
        return (round(low, 10), round(high + margin, 10))

    def in_prior(self, **values):
        """True if every given input lies inside its prior (not the widened training box)."""
        return all(self.priors[name][0] <= value <= self.priors[name][1] for name, value in values.items())

    def model_ranges(self, model):
        return {name: self.range_of(name) for name in MODEL_INPUTS[model]}

    def corrections(self):
        r"""Every correction the set's models need, in a fixed order.

        $N_\mathrm{eff}$ without massive neutrinos for `"lcdm"`; for the models with them, $N_\mathrm{eff}$ and
        $T_\mathrm{ncdm}$, the hierarchies, the single species and lists of masses.
        """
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
            elif p == "N_rel":
                ranges[p] = self.massless_range(MASSIVE_SPECIES[name])
            else:
                ranges[p] = self.range_of(p)
        if name in ("normal", "inverted"):
            smallest = minimum_sum(name) * (1 + 1e-3)
            ranges["m_nu"] = (max(ranges["m_nu"][0], round(smallest, 4)), ranges["m_nu"][1])
        return ranges

    def massless_range(self, n_massive):
        r"""The range of the massless species over the training box of $N_\mathrm{eff}$ and $T_\mathrm{ncdm}$.

        It starts from zero (CCL's rule), with

        $$
        N_\mathrm{rel} = N_\mathrm{eff} - n \left(\frac{T_\mathrm{ncdm}}{T_0}\right)^4.
        $$
        """
        from boltzemu.background import massless_species  # noqa: PLC0415

        (neff_low, neff_high), (t_low, t_high) = self.range_of("Neff"), self.range_of("T_ncdm")
        low = max(0.0, float(massless_species(neff_low, n_massive, t_high)))
        return (round(low, 6), round(float(massless_species(neff_high, n_massive, t_low)), 6))

    def hash_of(self, *parts):
        """A short hash of some fields of the configuration, by name: what a piece of data was made with."""
        values = {part: self.model_dump(mode="json").get(part) for part in parts}
        return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()[:12]

    def model_data_hash(self, model):
        """What the CLASS runs of a base emulator depend on."""
        recipe = dict(
            ranges=self.model_ranges(model),
            sizes=self.models[model].sizes,
            seeds=self.seeds,
            grids=self.grids.model_dump(mode="json"),
            reference=reference(),
            **self._sampling(MODEL_INPUTS[model]),
        )
        return hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()[:12]

    def _sampling(self, inputs):
        """What a recipe says of the inputs sampled in their logarithm: nothing if there are none, so that the hashes
        of the sets that sample every input uniformly stay as they were."""
        names = [name for name in inputs if name in self.log_sampled]
        return {"log_sampled": names} if names else {}

    def correction_data_hash(self, name):
        """What the pairs of CLASS runs of a correction depend on."""
        recipe = dict(
            ranges=self.correction_ranges(name),
            sizes=self.correction_sizes[name],
            seeds=self.correction_seeds,
            grids=self.grids.model_dump(mode="json"),
            reference=reference(),
            **self._sampling(CORRECTION_INPUTS[name]),
        )
        return hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()[:12]


def reference():
    r"""The universe the base emulators learn.

    Three equal masses (with massive neutrinos), $N_\mathrm{eff} = 3.044$, the neutrino temperature derived from it, and
    $T_\mathrm{CMB} = 2.7255$ K.
    """
    return {
        "n_massive_nu": 3,
        "mass_split": "equal",
        "Neff": PHYSICS.n_eff,
        "T_ncdm": PHYSICS.neutrino_temperature_ratio,
        "T_CMB": PHYSICS.t_cmb,
    }


def load_set_config(path=None, **overrides):
    """A validated set configuration from a TOML file (the shipped default's when None) and keyword overrides."""
    values = tomllib.loads(Path(path or DEFAULT_CONFIG).read_text())
    values.update(overrides)
    return SetConfig.model_validate(values)
