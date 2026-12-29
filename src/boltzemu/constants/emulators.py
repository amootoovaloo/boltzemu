"""The CLASS runs, the emulators and the building of sets."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ClassRuns:
    r"""CLASS, the reference: what it is asked for.

    Attributes:
        k_max: Largest wavenumber computed, $\mathrm{Mpc}^{-1}$ (beyond `SIGMA8.k_max`).
        z_max: Largest redshift computed.
        a_s: The amplitude of its runs (`Cosmology` normalises $P(k)$ itself).
        k_norm: Wavenumber where the transfer function is normalised to one, $\mathrm{Mpc}^{-1}$.
        retry_shift: Relative shift of $\omega_\mathrm{cdm}$ at each retry of a run that CLASS could not start.
        retries: How many times such a run is tried again.
    """

    k_max: float = 60.0
    z_max: float = 10.0
    a_s: float = 2.1e-9
    k_norm: float = 1e-5
    retry_shift: float = 1e-6
    retries: int = 3


@dataclass(frozen=True)
class Emulators:
    r"""What the emulators of CLASS assume, and the memory bounds of making their training data.

    Attributes:
        n_massive_nu: Degenerate massive neutrino species of the `"nu"`, `"nu_w"` and `"nu_w0wa"` emulators.
        runs_per_chunk: CLASS runs between two growth integrations, to bound the memory.
        baseline_batch: Cosmologies per vectorised growth integration.
    """

    n_massive_nu: int = 3
    runs_per_chunk: int = 1024
    baseline_batch: int = 256


@dataclass(frozen=True)
class SetBuild:
    r"""Building an emulator set (`emulator.build`).

    Attributes:
        correction_chunk: Pairs of CLASS runs saved together while generating a correction's data.
        manifest_version: Format of a set's manifest, `set.json`.
        check_per_model: Cosmologies of the final check per model, inside the prior.
        check_combinations: Cosmologies of the final check combining the splits and lists of masses with
            $N_\mathrm{eff}$, `T_ncdm` and dark energy.
        check_seed: Seed of the final check's Sobol design.
        check_redshifts: Redshifts of the final check.
        check_k_min: Smallest wavenumber of the final check, $\mathrm{Mpc}^{-1}$.
        check_k_max: Largest wavenumber of the final check.
        check_n_k: Log-spaced wavenumbers of the final check.
    """

    correction_chunk: int = 512
    manifest_version: int = 1
    check_per_model: int = 32
    check_combinations: int = 64
    check_seed: int = 99
    check_redshifts: tuple = (0.0, 1.0, 3.0)
    check_k_min: float = 1e-4
    check_k_max: float = 10.0
    check_n_k: int = 120


CLASS = ClassRuns()
EMULATORS = Emulators()
SET_BUILD = SetBuild()
