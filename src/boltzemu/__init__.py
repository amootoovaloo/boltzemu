"""boltzemu: the linear and nonlinear matter power spectrum from neural networks, and the observables
built on it (distances, angular power spectra, correlation functions, covariances), all in JAX."""

import jax

jax.config.update("jax_enable_x64", True)   # percent-level accuracy needs double precision

from boltzemu.cosmology import Cosmology  # noqa: E402
from boltzemu.observables import cells, correlations, covariances, distances, halofit, power  # noqa: E402
from boltzemu.observables.cells import NumberCounts, WeakLensing, angular_cl, angular_cl_matrix  # noqa: E402

__all__ = ["Cosmology", "NumberCounts", "WeakLensing", "angular_cl", "angular_cl_matrix", "cells",
           "correlations", "covariances", "distances", "halofit", "power"]
