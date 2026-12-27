"""Where boltzemu computes: CPU or GPU.

    import boltzemu as bp

    bp.set_device("gpu")          # or "cpu", or "auto" (the default: the GPU if there is one)
    bp.device()                   # the device in use, e.g. CudaDevice(id=0)
    with bp.on_device("cpu"):     # one computation elsewhere
        pk = bp.linear_matter_power(cosmo, k, a)

or, without changing code, the environment variable BOLTZEMU_DEVICE=cpu (read once, at import).

This sets JAX's default device, so it can be called at any time, also after JAX has started. The trained
weights and the module constants are not tied to a device: JAX moves them to where the computation runs.
The CLASS reference backends always run on the CPU (they are C code). A GPU needs a CUDA build of JAX
(uv sync --extra gpu), which includes the CPU too, so "cpu" works there as well.
"""

import contextlib
import os

import jax

CHOICES = ("auto", "cpu", "gpu")
ENVIRONMENT_VARIABLE = "BOLTZEMU_DEVICE"


def _resolve(choice):
    """The jax.Device for "auto", "cpu" or "gpu"."""
    if choice not in CHOICES:
        raise ValueError(f"device must be one of {CHOICES}, not {choice!r}")
    if choice in ("auto", "gpu"):
        try:
            return jax.devices("gpu")[0]
        except RuntimeError:
            if choice == "gpu":
                raise RuntimeError(
                    "no GPU found: install a CUDA build of JAX (uv sync --extra gpu) on a machine "
                    "with an NVIDIA GPU, or use set_device('cpu')"
                ) from None
    return jax.devices("cpu")[0]


def set_device(choice="auto"):
    """Compute on "cpu", "gpu", or "auto" (the GPU if there is one, otherwise the CPU). Returns the device."""
    chosen = _resolve(choice)
    jax.config.update("jax_default_device", chosen)
    return chosen


def device():
    """The device boltzemu computes on."""
    return jax.config.jax_default_device or jax.devices()[0]


@contextlib.contextmanager
def on_device(choice):
    """Compute on "cpu", "gpu" or "auto" inside a with block only."""
    with jax.default_device(_resolve(choice)):
        yield


def _from_environment():
    """Apply BOLTZEMU_DEVICE, if set (at import)."""
    choice = os.environ.get(ENVIRONMENT_VARIABLE)
    if choice:
        set_device(choice.strip().lower())
