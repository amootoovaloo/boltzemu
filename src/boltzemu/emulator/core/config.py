"""How a network is trained: its PCA, its shape and its optimisers, validated with pydantic.

Two kinds of numbers live in two places:

    constants.py   physical constants and the definitions a trained network depends on (fixed)
    config.py      how a network is trained (this file); what a set is built from is its configuration,
                   core/setconfig.py, which holds one EmulatorConfig for its base emulators and one for its corrections

Every setting has a default. The settings are frozen (no change after validation) and stored with the weights they
produced.
"""

from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, PositiveInt


class Settings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class EarlyStoppingConfig(Settings):
    """Stop a training stage once the validation error stops improving (training.EarlyStopping)."""

    validation_every: PositiveInt = 100     # steps between two validation checks
    patience: int = Field(20, ge=0)         # checks without improvement before stopping (0: never stop early)
    min_improvement: float = Field(0.01, ge=0, lt=1)   # an improvement lowers the best error by at least this fraction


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
