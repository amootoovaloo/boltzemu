"""Curvature, the CMB temperature, N_eff and neutrino mass hierarchies: the background, distances, P(k) and angular
spectra against CLASS. The corrections of the transfer emulators for hierarchies and N_eff are tested in
tests/emulator/test_corrections.py."""

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import quad

import boltzemu as bp
from boltzemu.backends import class_runs

warnings.filterwarnings("ignore")
BASE = dict(omega_cdm=0.12, omega_b=0.0224, h=0.67, n_s=0.965)
K = np.geomspace(1e-3, 10, 120)
Z = np.array([0.0, 1.0, 3.0])


def cosmology(**extension):
    return bp.Cosmology(**BASE, A_s=2.1e-9, transfer_function="emulator", growth="ode", **extension)


def against_class(cosmo):
    """P(k, z) of boltzemu over CLASS's, for each species."""
    pytest.importorskip("classy")
    run = class_runs.for_cosmology(cosmo, A_s=2.1e-9)
    ratios = {}
    for matter in ("cb", "total") if cosmo.n_massive_nu else ("cb",):
        ours = np.asarray(cosmo.with_matter(matter).linear_matter_power(K, 1 / (1 + Z)))
        theirs = np.array([class_runs.linear_power(run, K, z, cb=matter == "cb" and cosmo.n_massive_nu > 0) for z in Z])
        ratios[matter] = ours / theirs
    return ratios


@pytest.mark.parametrize("extension", [dict(Omega_k=0.05), dict(Omega_k=-0.05), dict(Neff=3.6), dict(T_CMB=2.8),
                                       dict(m_nu=0.12, mass_split="normal"), dict(m_nu=0.12, mass_split="inverted"),
                                       dict(m_nu=0.1, mass_split="single", Omega_k=0.03, Neff=2.8, T_CMB=2.7)])
def test_background_against_class(extension):
    pytest.importorskip("classy")
    cosmo = cosmology(**extension)
    run = class_runs.for_cosmology(cosmo)
    z = np.array([0.1, 0.5, 1.0, 3.0, 10.0, 1000.0])
    a = 1 / (1 + z)
    assert np.allclose(bp.angular_diameter_distance(cosmo, a), [run.angular_distance(x) for x in z], rtol=1e-5, atol=0)
    assert np.allclose(cosmo.expansion.hubble_ratio(a) * cosmo.H0, [run.Hubble(x) for x in z], rtol=1e-6, atol=0)
    assert np.isclose(bp.age_of_universe(cosmo, 1.0), run.age(), rtol=1e-5, atol=0)


def test_curved_volumes_and_derivatives():
    cosmo = cosmology(Omega_k=-0.08)
    for a in (0.9, 0.5, 0.2):
        integral = 4 * np.pi * quad(lambda x: float(bp.comoving_volume_element(cosmo, x)), a, 1, epsrel=1e-9)[0]
        assert np.isclose(bp.comoving_volume(cosmo, a), integral, rtol=1e-5, atol=0)

    def distance(omega_k):
        return bp.comoving_angular_distance(cosmology(Omega_k=omega_k), 0.5)

    finite = (distance(1e-4) - distance(-1e-4)) / 2e-4
    assert np.isclose(jax.grad(distance)(0.0), finite, rtol=1e-6, atol=0)


@pytest.mark.parametrize("extension", [dict(Omega_k=0.05), dict(Omega_k=-0.05), dict(T_CMB=2.65), dict(T_CMB=2.8),
                                       dict(Omega_k=0.08, m_nu=0.2, w0=-0.9, wa=-0.3),
                                       dict(T_CMB=2.8, Omega_k=-0.03, m_nu=0.1, w0=-0.8)])
@pytest.mark.slow
def test_power_spectrum_against_class(extension):
    # the extension alone: boltzemu over CLASS, divided by the same for the cosmology without it; shapes only (each
    # normalised at the smallest k), as the A_s normalisation is off by a few tenths of a percent with w != -1
    # (CLASS's dark-energy perturbations)
    reference = {name: extension[name] for name in ("m_nu", "n_massive_nu", "w0", "wa") if name in extension}
    ours, theirs = against_class(cosmology(**extension)), against_class(cosmology(**reference))
    tolerance = 5e-4 if not reference else 2.5e-3 if "Omega_k" in extension else 6e-4
    for matter in ours:
        ratio = ours[matter] / theirs[matter]
        assert np.allclose(ratio / ratio[:, :1], 1.0, rtol=0, atol=tolerance), matter
        if not reference:
            assert np.allclose(ratio, 1.0, rtol=0, atol=tolerance), matter


def test_the_curvature_scale():
    # on scales near the curvature radius the Poisson equation is (k^2 - 3 K) Phi: P grows by (1 - 3 K / k^2)^2. In a
    # closed universe CLASS's spectrum stops at its lowest mode (k ~ 2e-4 1/Mpc here)
    pytest.importorskip("classy")
    k = np.geomspace(3e-4, 2e-3, 20)
    for omega_k in (0.05, -0.05):
        cosmo, flat = cosmology(Omega_k=omega_k), cosmology()
        ours = np.asarray(cosmo.linear_matter_power(k, 1.0) / flat.linear_matter_power(k, 1.0))
        theirs = (class_runs.linear_power(class_runs.for_cosmology(cosmo, A_s=2.1e-9), k, 0.0)
                  / class_runs.linear_power(class_runs.for_cosmology(flat, A_s=2.1e-9), k, 0.0))
        assert np.allclose(ours, theirs, rtol=1e-3, atol=0)


@pytest.mark.slow
def test_halofit_in_a_curved_universe():
    classy = pytest.importorskip("classy")
    k = np.geomspace(1e-3, 10, 60)
    for omega_k in (0.05, -0.05):
        cosmo = cosmology(Omega_k=omega_k)
        settings = class_runs.settings(**BASE, Omega_k=omega_k)
        settings.update({"non linear": "halofit", "P_k_max_1/Mpc": 30})
        run = classy.Class()
        run.set(settings)
        run.compute()
        for z in (0.0, 1.0):
            ours = np.asarray(cosmo.nonlin_matter_power(k, 1 / (1 + z)) / cosmo.linear_matter_power(k, 1 / (1 + z)))
            theirs = class_runs.nonlinear_power(run, k, z) / class_runs.linear_power(run, k, z)
            assert np.allclose(ours, theirs, rtol=2e-3, atol=0)


@pytest.mark.slow
def test_cmb_lensing_in_a_curved_universe():
    # the change from the flat universe, against CLASS's own C_ell of the lensing potential
    classy = pytest.importorskip("classy")
    ell = np.array([20, 40, 100, 300, 1000, 2000])

    def spectra(omega_k):
        cosmo = cosmology(Omega_k=omega_k)
        settings = class_runs.settings(**BASE, Omega_k=omega_k)
        settings.update({"output": "lCl,mPk", "l_max_scalars": 2100, "P_k_max_1/Mpc": 30})
        run = classy.Class()
        run.set(settings)
        run.compute()
        theirs = (ell * (ell + 1)) ** 2 / 4 * run.raw_cl(2100)["pp"][ell]
        tracer = bp.CMBLensingTracer(cosmo)
        return np.asarray(bp.angular_cl(cosmo, tracer, tracer, ell, nonlinear=False)), theirs

    flat = spectra(0.0)
    for omega_k in (0.05, -0.05):
        ours, theirs = spectra(omega_k)
        assert np.allclose(ours / flat[0], theirs / flat[1], rtol=1.5e-3, atol=0)


@pytest.mark.slow
def test_inside_jit():
    # a Cosmology passed through jit has traced fields: the general formulas must give the same numbers
    cosmo = cosmology(Omega_k=0.02, T_CMB=2.75)
    direct = cosmo.linear_matter_power(K, 1 / (1 + Z))
    assert np.allclose(jax.jit(lambda c: c.linear_matter_power(K, 1 / (1 + Z)))(cosmo), direct, rtol=1e-10, atol=0)
    flat = cosmology()
    assert np.allclose(jax.jit(lambda c: c.linear_matter_power(K, 1 / (1 + Z)))(flat),
                       flat.linear_matter_power(K, 1 / (1 + Z)), rtol=1e-10, atol=0)
    tracer = bp.WeakLensing(np.linspace(0, 2, 100), np.exp(-((np.linspace(0, 2, 100) - 1) / 0.2) ** 2))
    ell = np.geomspace(10, 1000, 5)
    assert np.allclose(jax.jit(lambda c: bp.angular_cl(c, tracer, tracer, ell))(cosmo),
                       bp.angular_cl(cosmo, tracer, tracer, ell), rtol=1e-10, atol=0)


def test_what_is_refused():
    with pytest.raises(ValueError, match="smallest sum"):
        cosmology(m_nu=0.08, mass_split="inverted")
    with pytest.raises(ValueError, match="mass_split"):
        cosmology(m_nu=0.1, mass_split="degenerate")
    for extension in (dict(Omega_k=0.01), dict(Neff=3.5), dict(T_CMB=2.8), dict(m_nu=0.1, mass_split="normal")):
        with pytest.raises(ValueError, match="growth"):
            bp.Cosmology(**BASE, sigma8=0.8, transfer_function="emulator", growth="pinn",
                         **extension).growth_factor_unnorm(1 / 1.5)
    with pytest.raises(NotImplementedError, match="N_eff"):
        bp.Cosmology(**BASE, sigma8=0.8, Neff=3.5).linear_matter_power(K, 1.0)
    curved = cosmology(Omega_k=0.02)
    tracer = bp.NumberCounts(np.linspace(0, 1, 50), np.ones(50), np.ones(50))
    with pytest.raises(NotImplementedError, match="flat"):
        bp.angular_cl(curved, tracer, tracer, np.array([10.0]), l_limber=50)

    @jax.jit
    def traced(n_eff):
        return bp.Cosmology(**BASE, sigma8=0.8, transfer_function="emulator", growth="pinn",
                            Neff=n_eff).growth_factor_unnorm(1 / 1.5)

    with pytest.raises(Exception, match="growth"):
        traced(3.5)


def test_neutrino_masses():
    masses = bp.nu_masses(m_nu=0.12, mass_split="normal")
    assert np.isclose(jnp.sum(masses), 0.12, rtol=1e-12) and masses.shape == (3,)
    expansion = cosmology(m_nu=0.12, mass_split="normal").expansion
    assert np.allclose(expansion.masses, masses, rtol=1e-12, atol=0)
    assert cosmology(m_nu=0.1, mass_split="single").n_massive_nu == 1
