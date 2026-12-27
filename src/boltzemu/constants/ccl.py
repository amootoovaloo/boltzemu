"""CCL's own constants and parameters, with CCL's names, for scripts that read them."""

from dataclasses import dataclass


@dataclass(frozen=True)
class CCLPhysicalConstants:
    r"""CCL's `physical_constants` (CCL 3.3), with CCL's names and values, for scripts that read them (`jaxccl.compat`).
    boltzemu's own computations use `PHYSICS`.

    Attributes:
        CLIGHT: Speed of light, m/s.
        CLIGHT_HMPC: $c / (100\,\mathrm{km\,s^{-1}})$, $h^{-1}\mathrm{Mpc}$.
        DELTAM12_sq: $\Delta m^2_{21}$, $\mathrm{eV}^2$.
        DELTAM13_sq_neg: $\Delta m^2_{31}$ of the inverted hierarchy, $\mathrm{eV}^2$.
        DELTAM13_sq_pos: $\Delta m^2_{31}$ of the normal hierarchy, $\mathrm{eV}^2$.
        EV_IN_J: An electron-volt, J.
        GNEWT: Newton's constant, $\mathrm{m^3\,kg^{-1}\,s^{-2}}$.
        HPLANCK: Planck's constant, J s.
        KBOLTZ: Boltzmann's constant, J/K.
        MPC_TO_METER: A megaparsec, m.
        RHO_CRITICAL: The critical density over $h^2$, $M_\odot\,\mathrm{Mpc}^{-3}$.
        SOLAR_MASS: The Sun's mass, kg.
        STBOLTZ: Stefan-Boltzmann's constant, $\mathrm{W\,m^{-2}\,K^{-4}}$.
        YEAR: A year, s.
    """

    CLIGHT: float = 299792458.0
    CLIGHT_HMPC: float = 2997.92458
    DELTAM12_sq: float = 7.62e-05
    DELTAM13_sq_neg: float = -0.00243
    DELTAM13_sq_pos: float = 0.00255
    EV_IN_J: float = 1.602176634e-19
    GNEWT: float = 6.6743e-11
    HPLANCK: float = 6.62607015e-34
    KBOLTZ: float = 1.380649e-23
    MPC_TO_METER: float = 3.085677581491367e22
    RHO_CRITICAL: float = 277536627203.6856
    SOLAR_MASS: float = 1.988409871e30
    STBOLTZ: float = 5.670374419e-08
    YEAR: float = 31558149.7635456


@dataclass(frozen=True)
class CCLDefaultParams:
    """CCL's `DefaultParams` (CCL 3.3): its default CMB temperature (K) and massive-neutrino temperature (in units of
    it), for scripts that read them (`jaxccl.compat`). boltzemu's defaults are `PHYSICS`'s, CLASS's."""

    T_CMB: float = 2.7255
    T_ncdm: float = 0.71611


@dataclass(frozen=True)
class CCLGSLParams:
    """CCL's `gsl_params` (CCL 3.3): the tolerances of its GSL integrals and root finders, with CCL's defaults.
    boltzemu integrates on fixed grids, so they have no effect (`jaxccl.compat`)."""

    EPS_SCALEFAC_GROWTH: float = 1e-06
    INTEGRATION_DISTANCE_EPSREL: float = 1e-06
    INTEGRATION_EPSREL: float = 0.0001
    INTEGRATION_GAUSS_KRONROD_POINTS: int = 4
    INTEGRATION_KNL_EPSREL: float = 1e-05
    INTEGRATION_LIMBER_EPSREL: float = 0.0001
    INTEGRATION_LIMBER_GAUSS_KRONROD_POINTS: int = 4
    INTEGRATION_SIGMAR_EPSREL: float = 1e-05
    LENSING_KERNEL_SPLINE_INTEGRATION: bool = True
    NZ_NORM_SPLINE_INTEGRATION: bool = True
    N_ITERATION: int = 1000
    ODE_GROWTH_EPSREL: float = 1e-06
    ROOT_EPSREL: float = 0.0001
    ROOT_N_ITERATION: int = 1000


@dataclass(frozen=True)
class CCLSplineParams:
    """CCL's `spline_params` (CCL 3.3), with CCL's defaults. The sampling of P(k, a) tables (`A_SPLINE_*_PK`,
    `A_SPLINE_MAX`, `K_MIN`, `K_MAX`, `N_K`) sets `get_pk_spline_a` and `get_pk_spline_lk`, as in CCL; the others have
    no effect (`jaxccl.compat`)."""

    A_SPLINE_MAX: float = 1.0
    A_SPLINE_MIN: float = 0.1
    A_SPLINE_MINLOG: float = 0.0001
    A_SPLINE_MINLOG_PK: float = 0.01
    A_SPLINE_MINLOG_SM: float = 0.01
    A_SPLINE_MIN_PK: float = 0.1
    A_SPLINE_MIN_SM: float = 0.1
    A_SPLINE_NA: int = 250
    A_SPLINE_NA_PK: int = 40
    A_SPLINE_NA_SM: int = 13
    A_SPLINE_NLOG: int = 250
    A_SPLINE_NLOG_PK: int = 11
    A_SPLINE_NLOG_SM: int = 6
    A_SPLINE_TYPE: object = None
    CORR_SPLINE_TYPE: object = None
    DCHI_INTEGRATION: float = 5.0
    DLOGK_INTEGRATION: float = 0.025
    D_SPLINE_TYPE: object = None
    ELL_MAX_CORR: float = 60000.0
    ELL_MIN_CORR: float = 0.01
    K_MAX: float = 1000.0
    K_MAX_SPLINE: float = 50.0
    K_MIN: float = 5e-05
    K_SPLINE_TYPE: object = None
    LOGM_SPLINE_DELTA: float = 0.025
    LOGM_SPLINE_MAX: float = 17.0
    LOGM_SPLINE_MIN: float = 6.0
    LOGM_SPLINE_NM: int = 50
    M_SPLINE_TYPE: object = None
    N_ELL_CORR: int = 5000
    N_K: int = 167
    N_K_3DCOR: int = 100000
    PLIN_SPLINE_TYPE: object = None
    PNL_SPLINE_TYPE: object = None


CCL_PHYSICAL_CONSTANTS = CCLPhysicalConstants()
CCL_DEFAULT_PARAMS = CCLDefaultParams()
CCL_GSL_PARAMS = CCLGSLParams()
CCL_SPLINE_PARAMS = CCLSplineParams()
