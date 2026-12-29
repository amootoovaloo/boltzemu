"""Emulators: trained networks that each describe themselves, in folders of their own.

    core/        what every kind shares: descriptions (the contract a trained network carries), the registry
                 (names, BOLTZEMU_EMULATORS, the write guard of the shipped sets), inputs, the table emulator
                 (PCA + MLP), training, a set's configuration (setconfig.py) and the training settings (config.py)
    build/       a set built as a whole: CLASS runs, training, final check, manifest
    configs/     the shipped sets' configurations: narrowprior.toml (the default set) and wideprior.toml
    transfer/    loading the emulators of CLASS's transfer function and their corrections
    power/       emulators of P(k, z) itself, linear or nonlinear, trained from arrays from any source
    sets/        the sets shipped with the package; "default" is narrowprior

The public functions (bp.emulator.load, describe, train) are in api.py; they are imported on first use, since
the backends that evaluate the networks import this package's core.
"""

_API = ("EmulatorSet", "PowerEmulator", "TransferEmulators", "describe", "load", "train")


def __getattr__(name):
    if name in _API:
        from boltzemu.emulator import api  # noqa: PLC0415 (lazy: the backends import emulator.core)

        return getattr(api, name)
    raise AttributeError(f"module 'boltzemu.emulator' has no attribute {name!r}")


__all__ = list(_API)
