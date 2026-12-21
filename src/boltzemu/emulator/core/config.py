"""Settings of the training runs, validated with pydantic.

Three kinds of numbers live in three places:

    constants.py   physical constants and the definitions a trained network depends on (fixed)
    priors.py      the parameter box, and the training ranges derived from it
    config.py      how a network is trained: data grids and sizes, network sizes, optimisers (this file)

Every setting has a default, so the configurations need no file. A TOML file changes some of them:

    [class_data]                 [emulator]                   [growth]
    sizes = [4096, 512, 512]     batch_size = 1024            max_steps = 20000
                                 [emulator.early_stopping]
                                 patience = 0

    config = load_config("configs/nu_w.toml")       # an EmulatorRun: config.class_data, config.emulator

The settings are frozen (no change after validation) and stored with the weights they produced.
"""

import tomllib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, PositiveInt, model_validator

Model = Literal["lcdm", "nu", "nu_w", "nu_w0wa"]

# CLASS cosmologies per emulator (scrambled Sobol design, powers of 2): training, validation (for choosing
# settings) and test (held out until the end); more for more input dimensions
DEFAULT_SIZES = {"lcdm": (1024, 256, 256), "nu": (4096, 512, 512), "nu_w": (8192, 1024, 1024),
                 "nu_w0wa": (16384, 2048, 2048)}


class Settings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class EarlyStoppingConfig(Settings):
    """Stop a training stage once the validation error stops improving (training.EarlyStopping)."""

    validation_every: PositiveInt = 100     # steps between two validation checks
    patience: int = Field(20, ge=0)         # checks without improvement before stopping (0: never stop early)
    min_improvement: float = Field(0.01, ge=0, lt=1)   # an improvement lowers the best error by at least this fraction


class ClassDataConfig(Settings):
    """The CLASS training, validation and test sets of one emulator."""

    model: Model = "lcdm"
    k_min: PositiveFloat = 1e-5             # 1/Mpc: the emulated k grid covers the sigma8 integral
    k_max: PositiveFloat = 50.0
    n_k: PositiveInt = 1000                 # log-spaced k values
    z_max: float = Field(10.0, gt=0)        # redshifts 0 to z_max ...
    n_z: int = Field(51, ge=2)              # ... in n_z - 1 equal steps (0.2)
    n_s: PositiveFloat = 0.965              # n_s of the CLASS runs (T(k) does not depend on it)
    # training, validation and test set sizes; None: DEFAULT_SIZES
    sizes: tuple[PositiveInt, PositiveInt, PositiveInt] | None = None
    seeds: tuple[int, int, int] = (1, 2, 3)
    workers: PositiveInt = 24               # CLASS runs in parallel (one thread each)

    @model_validator(mode="after")
    def _check(self):
        if self.k_min >= self.k_max:
            raise ValueError(f"k_min ({self.k_min}) must be below k_max ({self.k_max})")
        if self.sizes is None:
            object.__setattr__(self, "sizes", DEFAULT_SIZES[self.model])
        return self


class EmulatorConfig(Settings):
    """PCA and network of one emulator, and how it is trained (Adam, then L-BFGS)."""

    pca_tolerance: PositiveFloat = 1e-4     # largest compression error on the validation set (ln T, any k and z)
    max_components: PositiveInt = 80
    pca_max_samples: PositiveInt = 8192     # training rows the PCA is fitted on (all of them up to this)
    width: PositiveInt = 128                # hidden units per layer
    depth: PositiveInt = 3                  # hidden layers
    adam_steps: int = Field(20000, ge=0)
    learning_rate: PositiveFloat = 1e-3     # start of the cosine decay ...
    final_learning_rate_fraction: float = Field(0.01, gt=0, le=1)   # ... down to this fraction of it
    batch_size: PositiveInt | None = None   # cosmologies per Adam step; None: the full training set
    lbfgs_steps: int = Field(20000, ge=0)   # always full batch; early stopping ends it once it stops improving
    lbfgs_memory: PositiveInt = 50
    seed: int = 0
    log_every: int = Field(2000, ge=0)
    early_stopping: EarlyStoppingConfig = EarlyStoppingConfig()


class EmulatorRun(Settings):
    """Everything boltzemu-emulator transfer generate and transfer train need."""

    class_data: ClassDataConfig = ClassDataConfig()
    emulator: EmulatorConfig = EmulatorConfig()


# pairs of CLASS runs per correction (training, validation, test)
CORRECTION_SIZES = {"normal": (512, 128, 128), "inverted": (512, 128, 128), "single": (512, 128, 128),
                    "n_eff": (1024, 256, 256), "n_eff_nu": (2048, 256, 256)}


class CorrectionConfig(Settings):
    """A correction to the transfer emulators (emulator.transfer.corrections): its CLASS pairs and its network."""

    name: Literal["normal", "inverted", "single", "n_eff", "n_eff_nu"]
    k_min: PositiveFloat = 1e-5             # 1/Mpc
    k_max: PositiveFloat = 50.0
    n_k: PositiveInt = 1000                 # log-spaced
    z_max: float = Field(10.0, gt=0)
    n_z: int = Field(21, ge=2)              # equal steps: the corrections change slowly with redshift
    n_s: PositiveFloat = 0.965
    sizes: tuple[PositiveInt, PositiveInt, PositiveInt] | None = None    # None: CORRECTION_SIZES
    seeds: tuple[int, int, int] = (11, 12, 13)
    workers: PositiveInt = 24
    emulator: EmulatorConfig = EmulatorConfig(pca_tolerance=5e-5)

    @model_validator(mode="after")
    def _check(self):
        if self.sizes is None:
            object.__setattr__(self, "sizes", CORRECTION_SIZES[self.name])
        return self


# per model: start of the network's domain (before it, D is the matter-radiation growing mode), network
# size and collocation points. With massive neutrinos the domain starts earlier, while they are still
# relativistic, so that the growing mode is exact there.
GROWTH_DEFAULTS = {
    "lcdm": dict(a_initial=1e-3, width=32, depth=2, n_collocation=32768, max_steps=20000),
    "nu": dict(a_initial=1e-5, width=64, depth=3, n_collocation=32768, max_steps=20000),
    "nu_w": dict(a_initial=1e-5, width=64, depth=3, n_collocation=32768, max_steps=20000),
    "nu_w0wa": dict(a_initial=1e-5, width=64, depth=3, n_collocation=65536, max_steps=20000),
}


class GrowthConfig(Settings):
    """A growth network N(s, inputs) and its training (L-BFGS on the equation residual at scrambled Sobol
    collocation points in s and the inputs). None: the model's value in GROWTH_DEFAULTS."""

    model: Model = "lcdm"
    a_initial: float | None = Field(None, gt=0, lt=1)
    width: PositiveInt | None = None
    depth: PositiveInt | None = None
    n_collocation: PositiveInt | None = None
    n_validation: PositiveInt = 4096        # random validation points (equation residual)
    collocation_seed: int = 1
    validation_seed: int = 12345
    max_steps: PositiveInt | None = None    # L-BFGS iterations
    lbfgs_memory: PositiveInt = 50
    tolerance: PositiveFloat = 1e-14        # stop once the loss is below it
    seed: int = 0
    log_every: int = Field(100, ge=0)
    early_stopping: EarlyStoppingConfig = EarlyStoppingConfig()

    @model_validator(mode="after")
    def _defaults(self):
        for name, value in GROWTH_DEFAULTS[self.model].items():
            if getattr(self, name) is None:
                object.__setattr__(self, name, value)
        return self


def load_config(path=None, kind=EmulatorRun, **overrides):
    """A validated configuration of a kind (EmulatorRun, GrowthConfig...) from a TOML file and keyword
    overrides; values missing from both keep their defaults. For GrowthConfig, the file's [growth] table
    is used."""
    values = {}
    if path is not None:
        values = tomllib.loads(Path(path).read_text())
        if kind is GrowthConfig:
            values = values.get("growth", {})
        elif kind is EmulatorRun:
            values = {key: values[key] for key in ("class_data", "emulator") if key in values}
    for key, value in overrides.items():                # "emulator.batch_size" sets a nested value
        *parents, name = key.split(".")
        table = values
        for parent in parents:
            table = table.setdefault(parent, {})
        table[name] = value
    return kind.model_validate(values)
