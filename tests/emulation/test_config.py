"""The training configurations: defaults, validation, TOML files, and short training runs that use them."""

import numpy as np
import pydantic
import pytest

from boltzemu.emulation.config import (DEFAULT_SIZES, ClassDataConfig, EmulatorConfig, EmulatorRun, GrowthConfig,
                             load_config)


def test_defaults():
    run = EmulatorRun()
    assert run.class_data.sizes == DEFAULT_SIZES["lcdm"]
    assert ClassDataConfig(model="nu_w").sizes == DEFAULT_SIZES["nu_w"]
    assert run.emulator.early_stopping.patience == 20


def test_validation():
    with pytest.raises(pydantic.ValidationError):
        ClassDataConfig(k_min=10.0, k_max=1.0)
    with pytest.raises(pydantic.ValidationError):
        EmulatorConfig(width=0)
    with pytest.raises(pydantic.ValidationError):
        EmulatorConfig(widht=64)                         # unknown names are refused, not ignored
    with pytest.raises(pydantic.ValidationError):
        ClassDataConfig(model="wcdm")


def test_frozen():
    with pytest.raises(pydantic.ValidationError):
        EmulatorConfig().width = 64


def test_toml_and_overrides(tmp_path):
    path = tmp_path / "run.toml"
    path.write_text('[class_data]\nmodel = "nu"\n\n[emulator]\nbatch_size = 512\n\n'
                    '[emulator.early_stopping]\npatience = 0\n\n[growth]\nmax_steps = 50\n')
    run = load_config(path, EmulatorRun, **{"emulator.width": 64})
    assert run.class_data.model == "nu" and run.class_data.sizes == DEFAULT_SIZES["nu"]
    assert (run.emulator.batch_size, run.emulator.width, run.emulator.early_stopping.patience) == (512, 64, 0)
    assert load_config(path, GrowthConfig).max_steps == 50


def test_emulator_training_runs():
    from boltzemu.emulation.transfer.network import train
    from boltzemu.emulation.transfer.pca import PCA

    rng = np.random.default_rng(0)
    params = rng.uniform([0.1, 0.02, 0.6], [0.14, 0.025, 0.8], (64, 3))
    y = np.sin(params @ rng.normal(size=(3, 20)))
    pca = PCA.fit(y, 3)
    config = EmulatorConfig(width=8, depth=1, adam_steps=30, lbfgs_steps=10, batch_size=16, log_every=0,
                            early_stopping={"validation_every": 10})
    network, history = train("lcdm", params, pca.encode(y), pca.arrays(), params[:8], y[:8], config)
    assert len(history) == 4 and np.isfinite(history[-1][3])


def test_growth_training_runs():
    from boltzemu.emulation.growth import train_growth

    config = GrowthConfig(model="nu_w0wa", width=4, depth=1, n_collocation=64, n_validation=16, max_steps=20,
                          log_every=0, early_stopping={"validation_every": 5})
    network, history = train_growth(config)
    assert len(history) == 20 and np.isfinite(history[-1])


def test_early_stopping_counts_slow_progress():
    from boltzemu.emulation.config import EarlyStoppingConfig
    from boltzemu.emulation.training import EarlyStopping

    stopper = EarlyStopping(EarlyStoppingConfig(patience=5, min_improvement=0.01))
    for i in range(50):                                  # 0.5% better at every check: 1% every two checks
        stopper.update(0.995**i, i)
        assert not stopper.should_stop()
    for _ in range(5):                                   # then no progress at all
        stopper.update(1.0, -1)
    assert stopper.should_stop() and stopper.best_weights == 49
