"""The training configurations: an emulator's settings, a set's configuration (defaults, validation, TOML files), and
a short training run."""

import numpy as np
import pydantic
import pytest

from boltzemu.emulator.core import table
from boltzemu.emulator.core.config import EarlyStoppingConfig, EmulatorConfig
from boltzemu.emulator.core.pca import PCA
from boltzemu.emulator.core.setconfig import SetConfig, default_priors, load_set_config
from boltzemu.emulator.core.training import EarlyStopping


def test_defaults():
    default = load_set_config()                       # the shipped set's configs/default.toml
    assert default.models["nu_w0wa"].sizes == (16384, 2048, 2048) and default.models["nu_w0wa"].width == 256
    assert default.priors == default_priors() and default.growth == "ccl"
    assert default.emulator.early_stopping.patience == 20 and default.correction_emulator.pca_tolerance == 5e-5


def test_validation():
    with pytest.raises(pydantic.ValidationError):
        EmulatorConfig(width=0)
    with pytest.raises(pydantic.ValidationError):
        EmulatorConfig(widht=64)                         # unknown names are refused, not ignored
    with pytest.raises(pydantic.ValidationError):
        SetConfig(models={"wcdm": {}})
    with pytest.raises(pydantic.ValidationError):
        SetConfig(growth="cb")                           # one growth factor, CCL's


def test_frozen():
    with pytest.raises(pydantic.ValidationError):
        EmulatorConfig().width = 64


def test_toml_and_overrides(tmp_path):
    path = tmp_path / "set.toml"
    path.write_text('name = "wide"\n\n[priors]\nm_nu = [0.06, 1.0]\n\n[models.nu]\nsizes = [2048, 256, 256]\n')
    config = load_set_config(path, workers=8)
    assert config.name == "wide" and config.workers == 8 and list(config.models) == ["nu"]
    assert config.model_ranges("nu")["m_nu"] == (0.0, 1.094) and config.priors["h"] == default_priors()["h"]   # >= 0


def test_emulator_training_runs():
    rng = np.random.default_rng(0)
    names, ranges = ["omega_cdm", "omega_b", "h"], {"omega_cdm": (0.1, 0.14), "omega_b": (0.02, 0.025), "h": (0.6, 0.8)}
    params = rng.uniform([0.1, 0.02, 0.6], [0.14, 0.025, 0.8], (64, 3))
    y = np.sin(params @ rng.normal(size=(3, 20)))
    pca = PCA.fit(y, 3)
    config = EmulatorConfig(width=8, depth=1, adam_steps=30, lbfgs_steps=10, batch_size=16, log_every=0,
                            early_stopping={"validation_every": 10})
    network, history = table.fit(names, ranges, params, pca.encode(y), pca.arrays(), params[:8], y[:8], config)
    assert len(history) == 4 and np.isfinite(history[-1][3])


def test_early_stopping_counts_slow_progress():
    stopper = EarlyStopping(EarlyStoppingConfig(patience=5, min_improvement=0.01))
    for i in range(50):                                  # 0.5% better at every check: 1% every two checks
        stopper.update(0.995**i, i)
        assert not stopper.should_stop()
    for _ in range(5):                                   # then no progress at all
        stopper.update(1.0, -1)
    assert stopper.should_stop() and stopper.best_weights == 49
