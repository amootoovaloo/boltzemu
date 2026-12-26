"""boltzemu: the linear and nonlinear matter power spectrum from neural networks, and the observables
built on it (distances, angular power spectra, correlation functions, covariances, the halo model), all in JAX.

    bp.Cosmology            the cosmology; its backends compute P(k, z) (boltzemu.backends)
    bp.<CCL name>           the CCL port (boltzemu.jaxccl): bp.comoving_radial_distance(cosmo, a), bp.angular_cl(...),
                            bp.halos.HMCalculator(...); `from boltzemu import jaxccl as ccl` reads like CCL code
    bp.to_ccl(cosmo)        the same cosmology in pyccl; bp.ccl_calculator(cosmo): pyccl on boltzemu's P(k, z)
    bp.emulator             trained networks: load, describe, train (boltzemu.emulator)
    bp.set_device           "cpu", "gpu" or "auto" (also BOLTZEMU_DEVICE; boltzemu.device)
    bp.set_logging          how much boltzemu reports: "INFO" (default), "DEBUG", None (also BOLTZEMU_LOG_LEVEL)
"""

import jax

jax.config.update("jax_enable_x64", True)   # percent-level accuracy needs double precision

from boltzemu import emulator, jaxccl  # noqa: E402
from boltzemu.device import _from_environment, device, on_device, set_device  # noqa: E402
from boltzemu.jaxccl import (  # noqa: E402
    DEFAULT_POWER_SPECTRUM,
    ISW,
    BaccoemuBaryons,
    BaccoemuLinear,
    BaccoemuNonlinear,
    BaryonsSchneider15,
    BaryonsvanDaalen19,
    CIBTracer,
    CMBLensing,
    CMBLensingTracer,
    CosmicemuMTIIPk,
    CosmicemuMTIVPk,
    Cosmology,
    CosmologyCalculator,
    CosmologyVanillaLCDM,
    ISWTracer,
    NumberCounts,
    NumberCountsTracer,
    Pk2D,
    Tk3D,
    Tracer,
    WeakLensing,
    WeakLensingTracer,
    ZPower,
    age_of_universe,
    angular_cl,
    angular_cl_cov_cNG,
    angular_cl_cov_SSC,
    angular_cl_matrix,
    angular_diameter_distance,
    baryons,
    cells,
    comoving_angular_distance,
    comoving_radial_distance,
    comoving_volume,
    comoving_volume_element,
    correlation,
    correlation_3d,
    correlation_3dRsd,
    correlation_3dRsd_avgmu,
    correlation_multipole,
    correlation_pi_sigma,
    correlations,
    covariances,
    distance_modulus,
    distances,
    get_density_kernel,
    get_kappa_kernel,
    get_lensing_kernel,
    growth_factor,
    growth_factor_unnorm,
    growth_rate,
    h_over_h0,
    halofit,
    halos,
    hubble_distance,
    kNL,
    linear_matter_power,
    linear_power,
    lookback_time,
    luminosity_distance,
    neutrinos,
    nl_pt,
    nonlin_matter_power,
    nonlin_power,
    nu_masses,
    omega_x,
    power,
    rho_x,
    scale_factor_of_chi,
    sigma2_B_disc,
    sigma2_B_from_mask,
    sigma8,
    sigma_critical,
    sigmaM,
    sigmaR,
    sigmaV,
    tSZTracer,
)
from boltzemu.log import set_logging  # noqa: E402
from boltzemu.modified_gravity import MuSigmaMG  # noqa: E402
from boltzemu.pyccl_bridge import ccl_calculator, ccl_parameters, to_ccl  # noqa: E402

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
    "WeakLensing", "WeakLensingTracer", "emulator", "jaxccl", "device", "on_device", "set_device", "set_logging",
    "CIBTracer", "tSZTracer", "ZPower", "MuSigmaMG", "Tracer", "DEFAULT_POWER_SPECTRUM",
    "CosmologyVanillaLCDM", "CosmologyCalculator", "CosmicemuMTIIPk", "CosmicemuMTIVPk", "BaccoemuLinear",
    "BaccoemuNonlinear", "BaccoemuBaryons",
    "linear_power", "nonlin_power", "to_ccl", "ccl_calculator",
    "ccl_parameters",
]

_from_environment()   # BOLTZEMU_DEVICE=cpu|gpu|auto
