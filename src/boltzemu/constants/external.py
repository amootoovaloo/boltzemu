"""The fixed numbers of other groups' emulators that boltzemu evaluates: their grids, boxes and normalisations, as
their codes and CCL use them."""

from dataclasses import dataclass


@dataclass(frozen=True)
class MiraTitanMassFunction:
    r"""The Mira-Titan mass function emulator (Bocquet et al. 2020; `halos.MassFuncBocquet20`).

    Attributes:
        box: Each parameter's range, (name, smallest, largest), as the emulator refuses beyond them.
        redshifts: The emulator's redshifts, in its order.
        log10_m_min: Smallest mass of its grid, $\log_{10}(M / h^{-1} M_\odot)$.
        log10_m_max: Largest mass of its grid, the same units.
        n_log10_m: Masses of its grid.
    """

    box: tuple = (
        ("omega_m", 0.12, 0.155),
        ("omega_b", 0.0215, 0.0235),
        ("omega_nu", 0.0, 0.01),
        ("n_s", 0.85, 1.05),
        ("h", 0.55, 0.85),
        ("sigma8", 0.7, 0.9),
        ("w0", -1.3, -0.7),
        ("w_b", 0.3, 1.3),
    )
    redshifts: tuple = (2.02, 1.61, 1.01, 0.656, 0.434, 0.242, 0.101, 0.0)
    log10_m_min: float = 13.0
    log10_m_max: float = 16.0
    n_log10_m: int = 3001


@dataclass(frozen=True)
class DarkEmulator:
    r"""The Dark Emulator's mass function (Nishimichi et al. 2019; `halos.MassFuncNishimichi19`).

    Attributes:
        box: Each parameter's range, (name, smallest, largest), as the emulator refuses beyond them.
        linear_box: The wider ranges of its linear quantities, the same form.
        omega_nu: $\omega_\nu$, fixed by Nishimichi et al., as in CCL.
        rho_crit: The emulator's critical density, $(h^{-1} M_\odot) / (h^{-1}\mathrm{Mpc})^3$.
        ln10: CCL's value of $\ln 10$, used where CCL uses it.
    """

    box: tuple = (
        ("omega_b", 0.0211375, 0.0233625),
        ("omega_c", 0.10782, 0.13178),
        ("Omega_de", 0.54752, 0.82128),
        ("ln(10^10 A_s)", 2.4752, 3.7128),
        ("n_s", 0.916275, 1.012725),
        ("w", -1.2, -0.8),
    )
    linear_box: tuple = (
        ("omega_b", 0.02025, 0.02425),
        ("omega_c", 0.0998, 0.1398),
        ("Omega_de", 0.4594, 0.9094),
        ("ln(10^10 A_s)", -float("inf"), float("inf")),
        ("n_s", 0.8645, 1.0645),
        ("w", -float("inf"), float("inf")),
    )
    omega_nu: float = 0.00064
    rho_crit: float = 2.77536627e11
    ln10: float = 2.30258509299


@dataclass(frozen=True)
class Baccoemu:
    r"""Baccoemu's normalisations (`jaxccl.baccoemu`).

    Attributes:
        a_s_unit: The unit of its amplitude, $A_s$ in units of $10^{-9}$.
        k_pivot: Its pivot scale, $\mathrm{Mpc}^{-1}$.
        no_wiggle_k_max: The largest wavenumber of its no-wiggle spectrum, $h\,\mathrm{Mpc}^{-1}$.
    """

    a_s_unit: float = 1e-9
    k_pivot: float = 0.05
    no_wiggle_k_max: float = 0.8


MIRA_TITAN_HMF = MiraTitanMassFunction()
DARK_EMULATOR = DarkEmulator()
BACCOEMU = Baccoemu()
