"""boltzemu: the linear and nonlinear matter power spectrum from neural networks, and the observables
built on it (distances, angular power spectra, correlation functions, covariances), all in JAX.

The top level follows CCL's names (boltzemu.ccl_style): bp.comoving_radial_distance(cosmo, a),
bp.linear_matter_power(cosmo, k, a), bp.WeakLensingTracer(cosmo, dndz=(z, n)), bp.angular_cl(...).
The submodules (bp.distances, bp.power, bp.cells, bp.correlations, bp.covariances, bp.halofit) hold the
same functions with boltzemu's own conventions (an axis for a even when it is a number).

bp.set_device("cpu" | "gpu" | "auto") or BOLTZEMU_DEVICE chooses where to compute (boltzemu.device)."""

import jax

jax.config.update("jax_enable_x64", True)   # percent-level accuracy needs double precision

from boltzemu import emulator  # noqa: E402
from boltzemu.ccl_style import (  # noqa: E402
    BaryonsSchneider15,
    BaryonsvanDaalen19,
    CMBLensingTracer,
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
    growth_factor,
    growth_factor_unnorm,
    growth_rate,
    kNL,
    linear_matter_power,
    nonlin_matter_power,
    omega_x,
    rho_x,
    sigma8,
    sigma_critical,
    sigmaM,
    sigmaR,
    sigmaV,
)
from boltzemu.cosmology import Cosmology  # noqa: E402
from boltzemu.device import _from_environment, device, on_device, set_device  # noqa: E402
from boltzemu.observables import (  # noqa: E402
    baryons,
    cells,
    correlations,
    covariances,
    distances,
    halofit,
    halos,
    power,
)
from boltzemu.observables.cells import ISW, CMBLensing, NumberCounts, WeakLensing, angular_cl_matrix  # noqa: E402
from boltzemu.observables.covariances import Tk3D, angular_cl_cov_cNG, angular_cl_cov_SSC, sigma2_B_disc  # noqa: E402
from boltzemu.observables.distances import (  # noqa: E402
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

__all__ = [
    # the cosmology, and boltzemu's own tracers and spectra
    "CMBLensing", "Cosmology", "ISW", "NumberCounts", "WeakLensing", "angular_cl", "angular_cl_matrix",
    # submodules
    "baryons", "cells", "correlations", "covariances", "distances", "emulator", "halofit", "halos", "power",
    # where to compute
    "device", "on_device", "set_device",
    # CCL's names
    "age_of_universe", "angular_cl_cov_cNG", "angular_cl_cov_SSC", "angular_diameter_distance",
    "BaryonsSchneider15", "BaryonsvanDaalen19", "CMBLensingTracer", "comoving_angular_distance",
    "comoving_radial_distance", "comoving_volume", "comoving_volume_element", "correlation", "correlation_3d",
    "correlation_3dRsd", "correlation_3dRsd_avgmu", "correlation_multipole", "correlation_pi_sigma",
    "distance_modulus", "get_density_kernel", "get_kappa_kernel", "get_lensing_kernel", "growth_factor",
    "growth_factor_unnorm", "growth_rate", "h_over_h0", "hubble_distance", "ISWTracer", "kNL",
    "linear_matter_power", "lookback_time", "luminosity_distance", "nonlin_matter_power", "NumberCountsTracer",
    "omega_x", "rho_x", "scale_factor_of_chi", "sigma2_B_disc", "sigma8", "sigma_critical", "sigmaM", "sigmaR",
    "sigmaV", "Tk3D", "WeakLensingTracer",
]

_from_environment()   # BOLTZEMU_DEVICE=cpu|gpu|auto
