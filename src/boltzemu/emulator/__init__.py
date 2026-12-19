"""Emulators: trained networks that each describe themselves, in folders of their own.

    core/        what every kind shares: descriptions (the contract a trained network carries), the registry
                 (names, BOLTZEMU_EMULATORS, the write guard of the default set), inputs, the table emulator
                 (PCA + MLP), training, and the recipe of boltzemu's own networks (priors.py, models.py, config.py)
    transfer/    boltzemu's emulators of CLASS's transfer function: data generation, training, storage
    growth/      boltzemu's physics-informed growth networks
    power/       emulators of P(k, z) itself, linear or nonlinear, trained from arrays from any source
    sets/        the sets shipped with the package; "default" holds the published networks

The public functions (bp.emulator.load, describe, train) are in api.py; they are imported on first use, since
the backends that evaluate the networks import this package's core.
"""

_API = ("EmulatorSet", "GrowthNetworks", "PowerEmulator", "TransferEmulators", "describe", "load", "train")


def __getattr__(name):
    if name in _API:
        from boltzemu.emulator import api  # noqa: PLC0415 (lazy: the backends import emulator.core)

        return getattr(api, name)
    raise AttributeError(f"module 'boltzemu.emulator' has no attribute {name!r}")


__all__ = list(_API)
