"""Choosing the device: set_device, on_device and the BOLTZEMU_DEVICE environment variable."""

import os
import subprocess
import sys

import jax
import pytest

import boltzemu as bp


def has_gpu():
    try:
        return bool(jax.devices("gpu"))
    except RuntimeError:
        return False


def test_cpu_and_auto():
    assert bp.set_device("cpu").platform == "cpu"
    assert bp.device().platform == "cpu"
    assert bp.set_device("auto").platform == ("gpu" if has_gpu() else "cpu")
    with bp.on_device("cpu"):
        assert bp.device().platform == "cpu"
    bp.set_device("auto")


def test_gpu_without_one_is_an_error():
    if has_gpu():
        pytest.skip("this machine has a GPU")
    with pytest.raises(RuntimeError, match="no GPU found"):
        bp.set_device("gpu")
    with pytest.raises(ValueError, match="device must be one of"):
        bp.set_device("tpu")


def test_environment_variable():
    code = "import boltzemu as bp; print(bp.device().platform)"
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env={**os.environ, "BOLTZEMU_DEVICE": "cpu"},
        check=True,
    )
    assert result.stdout.strip() == "cpu"
