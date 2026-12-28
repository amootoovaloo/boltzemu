"""Every fixed number of boltzemu, grouped by what uses it, one module per topic.

Each group is a frozen dataclass with one instance, named in capitals:

    from boltzemu.constants import PHYSICS, LIMBER
    PHYSICS.c_km_s           # 299792.458
    LIMBER.n_z               # redshifts of the Limber integral

Physical constants and conventions are in `PHYSICS`; the others are numerical settings (grids, quadrature nodes,
ranges) chosen so that the results are converged to well below the accuracy of the emulators. Units: Mpc, km/s, K,
eV and solar masses unless stated.

The emulators depend on some of these values (`PHYSICS.t_cmb`, `PHYSICS.n_eff`, `CLASS.k_norm`,
`EMULATORS.n_massive_nu`): each trained emulator records them, and is refused if they change
(`boltzemu.emulator.core.description`).
"""

from boltzemu.constants.ccl import (
    CCL_DEFAULT_PARAMS,
    CCL_GSL_PARAMS,
    CCL_PHYSICAL_CONSTANTS,
    CCL_SPLINE_PARAMS,
    CCLDefaultParams,
    CCLGSLParams,
    CCLPhysicalConstants,
    CCLSplineParams,
)
from boltzemu.constants.emulators import (
    CLASS,
    EMULATORS,
    SET_BUILD,
    ClassRuns,
    Emulators,
    SetBuild,
)
from boltzemu.constants.external import (
    BACCOEMU,
    DARK_EMULATOR,
    MIRA_TITAN_HMF,
    Baccoemu,
    DarkEmulator,
    MiraTitanMassFunction,
)
from boltzemu.constants.halos import (
    HALOS,
    TRISPECTRUM,
    HaloModel,
    Trispectrum,
)
from boltzemu.constants.nonlinear import (
    BARYONS,
    HALOFIT,
    HMCODE,
    BaryonicFeedback,
    Halofit,
    HMcode,
)
from boltzemu.constants.observables import (
    COVARIANCES,
    FFTLOG,
    LIMBER,
    NONLIMBER,
    Covariances,
    FFTLog,
    Limber,
    NonLimber,
)
from boltzemu.constants.perturbation import (
    LPT,
    PERTURBATION,
    LagrangianPT,
    PerturbationTheory,
)
from boltzemu.constants.physics import (
    BACKGROUND,
    GROWTH,
    PHYSICS,
    SIGMA8,
    Background,
    Growth,
    Physics,
    Sigma8Integral,
)
from boltzemu.constants.scripts import (
    BANNER,
    COVER_SIMULATION,
    GLANCE_FIGURE,
    PK_EXPLORER,
    TRAIN_YOUR_OWN,
    Banner,
    CoverSimulation,
    GlanceFigure,
    PkExplorer,
    TrainYourOwn,
)

__all__ = [
    "PHYSICS",
    "SIGMA8",
    "BACKGROUND",
    "GROWTH",
    "Physics",
    "Sigma8Integral",
    "Background",
    "Growth",
    "CLASS",
    "EMULATORS",
    "SET_BUILD",
    "ClassRuns",
    "Emulators",
    "SetBuild",
    "HALOFIT",
    "HMCODE",
    "BARYONS",
    "BaryonicFeedback",
    "Halofit",
    "HMcode",
    "HALOS",
    "TRISPECTRUM",
    "HaloModel",
    "Trispectrum",
    "COVARIANCES",
    "LIMBER",
    "NONLIMBER",
    "FFTLOG",
    "Covariances",
    "Limber",
    "NonLimber",
    "FFTLog",
    "PERTURBATION",
    "LPT",
    "PerturbationTheory",
    "LagrangianPT",
    "CCL_PHYSICAL_CONSTANTS",
    "CCL_DEFAULT_PARAMS",
    "CCL_GSL_PARAMS",
    "CCL_SPLINE_PARAMS",
    "CCLPhysicalConstants",
    "CCLDefaultParams",
    "CCLGSLParams",
    "CCLSplineParams",
    "MiraTitanMassFunction",
    "DarkEmulator",
    "Baccoemu",
    "MIRA_TITAN_HMF",
    "DARK_EMULATOR",
    "BACCOEMU",
    "CoverSimulation",
    "GlanceFigure",
    "PkExplorer",
    "Banner",
    "TrainYourOwn",
    "COVER_SIMULATION",
    "GLANCE_FIGURE",
    "PK_EXPLORER",
    "BANNER",
    "TRAIN_YOUR_OWN",
]
