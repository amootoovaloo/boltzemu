"""Functions compiled first and then called without jit give the same results: no cache keeps a value traced inside
jit (fixed grids and cached tables are NumPy, made into JAX arrays where they are used)."""

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import boltzemu as bp

warnings.filterwarnings("ignore")
P = dict(omega_b=0.0224, h=0.67, n_s=0.965, sigma8=0.81)
Z = np.linspace(0.01, 2.5, 600)
ELL = np.geomspace(2, 3e4, 200)


def cosmology(omega_cdm):
    return bp.Cosmology(omega_cdm=omega_cdm, **P)


def shear(cosmo):
    return bp.WeakLensingTracer(cosmo, dndz=(Z, np.exp(-0.5 * ((Z - 0.8) / 0.15) ** 2)))


def angular(omega_cdm):
    c = cosmology(omega_cdm)
    cl = bp.angular_cl(c, shear(c), shear(c), ELL)
    return bp.correlation(c, ell=ELL, C_ell=cl, theta=np.geomspace(0.01, 3, 10), type="GG+")


def three_dimensional(omega_cdm):
    return bp.correlation_3d(cosmology(omega_cdm), r=np.geomspace(1, 100, 10), a=1.0)


def einasto(omega_cdm):
    hm = bp.halos
    hmc = hm.HMCalculator(
        mass_function=hm.MassFuncTinker08(mass_def="200m"),
        halo_bias=hm.HaloBiasTinker10(mass_def="200m"),
        mass_def="200m",
    )
    profile = hm.HaloProfileEinasto(mass_def="200m", concentration=hm.ConcentrationDuffy08(mass_def="200m"))
    return hm.halomod_power_spectrum(cosmology(omega_cdm), hmc, jnp.logspace(-3, 1, 50), 1.0, profile)


@pytest.mark.slow
@pytest.mark.parametrize("function", [angular, three_dimensional, einasto], ids=["xi", "xi_3d", "einasto"])
def test_compiled_first_then_without_jit(function):
    compiled = np.asarray(jax.jit(function)(0.12))
    assert np.allclose(np.asarray(function(0.12)), compiled, rtol=1e-10, atol=0)
