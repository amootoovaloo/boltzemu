"""The CCL port, in JAX: what CCL computes from a cosmology, with CCL's names and call signatures.

    from boltzemu import jaxccl as ccl               # reads like CCL code (also available as bp.<name>)

    cosmo = ccl.Cosmology(Omega_c=0.27, Omega_b=0.05, h=0.67, n_s=0.965, sigma8=0.81, transfer_function="emulator")
    chi = ccl.comoving_radial_distance(cosmo, a)
    shear = ccl.WeakLensingTracer(cosmo, dndz=(z, n))
    cl = ccl.angular_cl(cosmo, shear, shear, ell)
    hmc = ccl.halos.HMCalculator(mass_function=ccl.halos.MassFuncTinker08(mass_def="200m"),
                                 halo_bias=ccl.halos.HaloBiasTinker10(mass_def="200m"), mass_def="200m")

Modules, as CCL's: distances (CCL's background), power, cells (tracers and Limber spectra), correlations,
covariances, baryons, halos (the halo model, laid out as ccl.halos), and halofit (Cosmology's nonlinear backend,
boltzemu.backends.nonlinear, re-exported). names holds the CCL-named wrappers (a scalar a gives arrays shaped like
k). The modules' own functions keep boltzemu's conventions (an axis for a even when it is a number). jaxccl builds
on Cosmology and the backends, and never imports the emulators (tests/test_architecture.py).
"""

import sys

from boltzemu.backends.nonlinear import halofit
from boltzemu.cosmology import Cosmology
from boltzemu.jaxccl import (
    baccoemu,
    baryons,
    cells,
    compat,
    correlations,
    cosmicemu,
    covariances,
    distances,
    halos,
    methods,
    neutrinos,
    nl_pt,
    power,
)
from boltzemu.jaxccl.baccoemu import BaccoemuBaryons, BaccoemuLinear, BaccoemuNonlinear
from boltzemu.jaxccl.calculator import CosmologyCalculator
from boltzemu.jaxccl.cells import (
    ISW,
    CMBLensing,
    NumberCounts,
    Tracer,
    WeakLensing,
    ZPower,
    angular_cl_matrix,
)
from boltzemu.jaxccl.compat import (
    CCLDeprecationWarning,
    CCLError,
    CCLParameters,
    CCLWarning,
    CorrelationMethods,
    CorrelationTypes,
    DefaultParams,
    EmulatorPk,
    ExtrapolationMethods,
    IntegrationMethods,
    MatterPowerSpectra,
    NeutrinoMassSplits,
    NzTracer,
    Species,
    TransferFunctions,
    check,
    debug_mode,
    gsl_params,
    physical_constants,
    spline_params,
    update_warning_verbosity,
    warnings,
)
from boltzemu.jaxccl.cosmicemu import CosmicemuMTIIPk, CosmicemuMTIVPk
from boltzemu.jaxccl.covariances import (
    Tk3D,
    angular_cl_cov_cNG,
    angular_cl_cov_SSC,
    sigma2_B_disc,
    sigma2_B_from_mask,
)
from boltzemu.jaxccl.distances import (
    age_of_universe,
    angular_diameter_distance,
    comoving_angular_distance,
    comoving_radial_distance,
    comoving_volume,
    comoving_volume_element,
    distance_modulus,
    h_over_h0,
    hubble_distance,
    lookback_time,
    luminosity_distance,
    scale_factor_of_chi,
)
from boltzemu.jaxccl.methods import (
    compute_distances,
    get_camb_pk_lin,
    get_class_pk_lin,
    get_isitgr_pk_lin,
    parse_pk,
    parse_pk2d,
)
from boltzemu.jaxccl.names import (
    DEFAULT_POWER_SPECTRUM,
    BaryonsSchneider15,
    BaryonsvanDaalen19,
    CIBTracer,
    CMBLensingTracer,
    CosmologyVanillaLCDM,
    ISWTracer,
    NumberCountsTracer,
    WeakLensingTracer,
    angular_cl,
    correlation,
    correlation_3d,
    correlation_3dRsd,
    correlation_3dRsd_avgmu,
    correlation_multipole,
    correlation_pi_sigma,
    get_density_kernel,
    get_kappa_kernel,
    get_lensing_kernel,
    get_pk_spline_a,
    get_pk_spline_lk,
    growth_factor,
    growth_factor_unnorm,
    growth_rate,
    kNL,
    linear_matter_power,
    linear_power,
    nonlin_matter_power,
    nonlin_power,
    omega_x,
    rho_x,
    sigma8,
    sigma_critical,
    sigmaM,
    sigmaR,
    sigmaV,
    tSZTracer,
)
from boltzemu.jaxccl.neutrinos import nu_masses
from boltzemu.jaxccl.pk2d import Pk2D
from boltzemu.modified_gravity import MuSigmaMG  # noqa: E402

__version__ = __import__("importlib.metadata").metadata.version("boltzemu")   # CCL's ccl.__version__: boltzemu's

methods.attach(Cosmology, sys.modules[__name__], halos, nl_pt)   # CCL's methods: cosmo.angular_cl(...), cosmo["h"]

__all__ = [
    "age_of_universe", "angular_cl", "angular_cl_cov_cNG", "angular_cl_cov_SSC", "angular_cl_matrix",
    "angular_diameter_distance", "baryons", "BaryonsSchneider15", "BaryonsvanDaalen19", "cells", "CMBLensing",
    "CMBLensingTracer", "comoving_angular_distance", "comoving_radial_distance", "comoving_volume",
    "comoving_volume_element", "correlation", "correlation_3d", "correlation_3dRsd", "correlation_3dRsd_avgmu",
    "correlation_multipole", "correlation_pi_sigma", "correlations", "Cosmology", "covariances", "distance_modulus",
    "distances", "get_density_kernel", "get_kappa_kernel", "get_lensing_kernel", "growth_factor",
    "growth_factor_unnorm", "growth_rate", "h_over_h0", "halofit", "halos", "hubble_distance", "ISW", "ISWTracer",
    "kNL", "linear_matter_power", "lookback_time", "luminosity_distance", "nonlin_matter_power", "NumberCounts",
    "neutrinos", "nl_pt", "nu_masses", "NumberCountsTracer", "omega_x", "power", "rho_x", "scale_factor_of_chi",
    "sigma2_B_disc", "sigma2_B_from_mask", "sigma8", "sigma_critical", "sigmaM", "sigmaR", "sigmaV", "Pk2D", "Tk3D",
    "WeakLensing", "WeakLensingTracer", "CIBTracer", "tSZTracer", "ZPower", "MuSigmaMG", "Tracer",
    "DEFAULT_POWER_SPECTRUM", "__version__", "CosmologyVanillaLCDM", "CosmologyCalculator", "CosmicemuMTIIPk",
    "CosmicemuMTIVPk", "BaccoemuLinear", "BaccoemuNonlinear", "BaccoemuBaryons",
    "linear_power", "nonlin_power", "get_pk_spline_a", "get_pk_spline_lk",
    "Baryons", "BaryonsBaccoemu", "CCLDeprecationWarning", "CCLError", "CCLWarning", "CorrelationMethods",
    "CorrelationTypes", "EmulatorPk", "ExtrapolationMethods", "IntegrationMethods", "MatterPowerSpectra",
    "NeutrinoMassSplits", "NzTracer", "Species", "TransferFunctions", "check", "debug_mode",
    "update_warning_verbosity", "warnings", "compute_distances", "get_camb_pk_lin", "get_class_pk_lin",
    "get_isitgr_pk_lin", "parse_pk", "parse_pk2d", "gsl_params", "physical_constants", "spline_params",
    "CCLParameters", "DefaultParams",
]

Baryons = baryons.Baryons
BaryonsBaccoemu = baccoemu.BaryonsBaccoemu
compat.register(cells, cosmicemu, baccoemu)
compat.register_updates(halos.HaloProfile, halos.Profile2pt, halos.massdef.HMIngredients, baryons.Baryons,
                        nl_pt.PTTracer)
