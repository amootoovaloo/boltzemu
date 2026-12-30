"""Distances, halofit, Limber C_ell, correlation functions and covariances, against CLASS, CCL and
brute-force references; and their derivatives against finite differences."""

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.interpolate import CubicSpline
from scipy.special import jv, spherical_jn

import boltzemu as bp
from boltzemu import correlations, covariances, distances, halofit, power
from boltzemu.backends import class_runs
from boltzemu.backends.class_runs import settings
from boltzemu.constants import PHYSICS

warnings.filterwarnings("ignore")
H = 0.67
EXTENDED = dict(m_nu=0.15, w0=-0.9, wa=-0.5)
Z = np.linspace(0, 3, 600)
NZ_LENS = np.exp(-0.5 * ((Z - 0.5) / 0.1) ** 2)
NZ_SOURCE = np.exp(-0.5 * ((Z - 1.0) / 0.15) ** 2)


def cosmology(extended=False, **kw):
    return bp.Cosmology(
        omega_cdm=0.12,
        omega_b=0.0224,
        h=H,
        n_s=0.965,
        sigma8=0.81,
        transfer_function="emulator",
        **(dict(EXTENDED, mass_split="equal") if extended else {}),
        **kw,
    )


def class_run(extended=False, nonlinear=False, wa=-0.5):
    classy = pytest.importorskip("classy")

    s = settings(0.12, 0.0224, H, 0.965, **({"m_nu": 0.15, "n_massive": 3, "w0": -0.9, "wa": wa} if extended else {}))
    if nonlinear:
        s["non linear"] = "halofit"
    c = classy.Class()
    c.set(s)
    c.compute()
    return c


@pytest.mark.parametrize("extended", [False, True])
def test_distances_against_class(extended):
    c, cosmo = class_run(extended), cosmology(extended)
    z = np.array([0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 1000.0])
    a = 1 / (1 + z)
    assert np.allclose(
        distances.angular_diameter_distance(cosmo, a), [c.angular_distance(zi) for zi in z], rtol=5e-6, atol=0
    )
    assert np.allclose(
        distances.luminosity_distance(cosmo, a), [c.luminosity_distance(zi) for zi in z], rtol=5e-6, atol=0
    )
    assert np.isclose(float(distances.age_of_universe(cosmo)), c.age(), rtol=5e-6)
    chi = distances.comoving_radial_distance(cosmo, a)
    assert np.allclose(distances.scale_factor_of_chi(cosmo, chi), a, rtol=1e-10, atol=0)


@pytest.mark.parametrize("extended, matter", [(False, "cb"), (True, "cb")])
def test_halofit_against_class(extended, matter):
    # all matter with massive neutrinos, and w_a != 0, differ from CLASS by design (CLASS's halo term and its w(z);
    # boltzemu follows CCL's): against CCL below. Constant w here, the same in both codes.
    c = class_run(extended, nonlinear=True, wa=0.0)
    use_cb = extended and matter == "cb"
    sigma8 = c.sigma8_cb() if use_cb else c.sigma8()
    cosmo = bp.Cosmology(
        omega_cdm=0.12,
        omega_b=0.0224,
        h=H,
        n_s=0.965,
        sigma8=sigma8,
        transfer_function="emulator",
        matter=matter,
        **(dict(EXTENDED, wa=0.0) if extended else {}),
    )
    k, z = np.logspace(-3, np.log10(30), 80), np.array([0.0, 1.0, 3.0])
    reference = np.array([class_runs.nonlinear_power(c, k, zi, cb=use_cb) for zi in z])
    assert np.max(np.abs(np.asarray(cosmo.nonlin_matter_power(k, 1 / (1 + z))) / reference - 1)) < 1e-3


@pytest.mark.parametrize("dark_energy", [{}, dict(w0=-0.9, wa=-0.5)])
def test_halofit_with_neutrinos_against_ccl(dark_energy):
    # CCL's halofit on boltzemu's linear spectrum of all matter: the same formula, Bird et al.'s terms and w = w0 as
    # CCL's
    ccl = pytest.importorskip("pyccl")
    cosmo = bp.Cosmology(
        omega_cdm=0.12,
        omega_b=0.0224,
        h=H,
        n_s=0.965,
        A_s=2.1e-9,
        m_nu=0.1,
        transfer_function="emulator",
        matter="total",
        **dark_energy,
    )
    grid_k, grid_a = np.geomspace(1e-5, 50, 2000), np.linspace(0.15, 1, 60)
    linear = np.asarray(cosmo.linear_matter_power(grid_k, grid_a))
    theirs = ccl.CosmologyCalculator(
        **bp.ccl_parameters(cosmo),
        nonlinear_model="halofit",
        pk_linear={"a": grid_a, "k": grid_k, "delta_matter:delta_matter": linear},
    )
    k = np.geomspace(1e-2, 5, 100)
    for a in (0.25, 0.5, 1.0):
        mine = np.asarray(cosmo.nonlin_matter_power(k, a))
        assert np.max(np.abs(mine / ccl.nonlin_matter_power(theirs, k, a) - 1)) < 1e-4


@pytest.mark.slow
def test_halofit_at_high_redshift_against_ccl():
    # past z ~ 11 the nonlinear scale lies beyond k = 10^3 Mpc^-1: the integrals continue with the spectrum
    # extrapolated as CCL extrapolates its tables, so the two agree there as they do today
    ccl = pytest.importorskip("pyccl")
    cosmo = bp.Cosmology(omega_cdm=0.12, omega_b=0.0224, h=H, n_s=0.965, sigma8=0.81, transfer_function="eisenstein_hu")
    theirs = bp.to_ccl(cosmo, transfer_function="eisenstein_hu", matter_power_spectrum="halofit")
    k = np.geomspace(1e-2, 5, 60)
    for a in (0.08, 0.05, 0.03, 0.02):
        boost = np.asarray(cosmo.nonlin_matter_power(k, a))[-1] / np.asarray(cosmo.linear_matter_power(k, a))[-1]
        assert boost > 1.01  # a nonlinear correction, where boltzemu used to give the linear spectrum
        mine = np.asarray(cosmo.nonlin_matter_power(k, a))
        assert np.max(np.abs(mine / ccl.nonlin_matter_power(theirs, k, a) - 1)) < 1e-3


def test_halofit_formula_with_class_linear_input():
    # the formula alone, fed with CLASS's own linear spectrum
    c = class_run(nonlinear=True)
    cosmo = cosmology()
    k = np.logspace(-3, np.log10(30), 80)
    grid_k = np.asarray(halofit.K_GRID)
    for z in (0.0, 2.0):
        linear = np.where(grid_k < 59, class_runs.linear_power(c, np.minimum(grid_k, 59), z), 0.0)  # CLASS: k < 59
        grid = linear * grid_k**3 / (2 * np.pi**2)
        at_k = class_runs.linear_power(c, k, z) * k**3 / (2 * np.pi**2)
        om, ode, w = (float(v) for v in halofit.background_at(cosmo, z))
        mine = halofit.halofit_delta2(jnp.asarray(grid), jnp.asarray(at_k), jnp.asarray(k), H, om, ode, w, 0.0)
        assert np.max(np.abs(np.asarray(mine) * 2 * np.pi**2 / k**3 / class_runs.nonlinear_power(c, k, z) - 1)) < 1e-4


def test_sigma8_and_growth():
    cosmo = cosmology()
    assert np.isclose(float(power.sigma8(cosmo)[0]), 0.81, rtol=1e-6)
    c = class_run()
    z = np.array([0.5, 1.0, 2.0])
    reference = [c.scale_independent_growth_factor_f(zi) for zi in z]
    assert np.allclose(power.growth_rate(cosmo, 1 / (1 + z)), reference, rtol=1e-4, atol=0)


def _ccl_setup(cosmo):
    ccl = pytest.importorskip("pyccl")
    cc = ccl.Cosmology(
        Omega_c=0.12 / H**2,
        Omega_b=0.0224 / H**2,
        h=H,
        n_s=0.965,
        sigma8=0.81,
        T_CMB=PHYSICS.t_cmb,
        Neff=PHYSICS.n_eff,
        m_nu=0.0,
        transfer_function="eisenstein_hu",
    )
    z_tab = np.linspace(0, 3.5, 120)[::-1]
    k_tab = np.logspace(-5, 3, 600)
    pk = ccl.Pk2D(
        a_arr=1 / (1 + z_tab),
        lk_arr=np.log(k_tab),
        pk_arr=np.log(np.asarray(cosmo.nonlin_matter_power(k_tab, 1 / (1 + z_tab)))),
        is_logp=True,
    )
    return ccl, cc, pk


@pytest.mark.slow
def test_angular_cl_against_ccl():
    # same nonlinear P(k, z) in both codes: this tests the kernels, prefactors and the Limber integral
    cosmo = cosmology()
    ccl, cc, pk = _ccl_setup(cosmo)
    ones = np.ones_like(Z)
    ours = {
        "shear": bp.WeakLensing(Z, NZ_SOURCE),
        "shear+IA": bp.WeakLensing(Z, NZ_SOURCE, ones),
        "counts": bp.NumberCounts(Z, NZ_LENS, 1.5 * ones),
        "counts+mag": bp.NumberCounts(Z, NZ_LENS, 1.5 * ones, 0.4 * ones),
    }
    theirs = {
        "shear": ccl.WeakLensingTracer(cc, dndz=(Z, NZ_SOURCE)),
        "shear+IA": ccl.WeakLensingTracer(cc, dndz=(Z, NZ_SOURCE), ia_bias=(Z, ones)),
        "counts": ccl.NumberCountsTracer(cc, has_rsd=False, dndz=(Z, NZ_LENS), bias=(Z, 1.5 * ones)),
        "counts+mag": ccl.NumberCountsTracer(
            cc, has_rsd=False, dndz=(Z, NZ_LENS), bias=(Z, 1.5 * ones), mag_bias=(Z, 0.4 * ones)
        ),
    }
    ell = np.geomspace(10, 3000, 15)
    for one, two in [
        ("shear", "shear"),
        ("shear+IA", "shear+IA"),
        ("counts", "counts"),
        ("counts", "shear"),
        ("counts+mag", "counts+mag"),
        ("counts+mag", "shear"),
    ]:
        mine = np.asarray(bp.angular_cl(cosmo, ours[one], ours[two], ell))
        assert np.max(np.abs(mine / ccl.angular_cl(cc, theirs[one], theirs[two], ell, p_of_k_a=pk) - 1)) < 1e-3


def test_rsd_against_exact():
    # Limber RSD against CCL's exact (non-Limber, FKEM) C_ell, with the linear spectrum
    cosmo = cosmology()
    ccl = pytest.importorskip("pyccl")
    cc = ccl.Cosmology(
        Omega_c=0.12 / H**2,
        Omega_b=0.0224 / H**2,
        h=H,
        n_s=0.965,
        sigma8=0.81,
        T_CMB=PHYSICS.t_cmb,
        Neff=PHYSICS.n_eff,
        m_nu=0.0,
        transfer_function="eisenstein_hu",
    )
    z_tab = np.linspace(0, 3.5, 120)[::-1]
    k_tab = np.logspace(-5, 3, 600)
    pk = ccl.Pk2D(
        a_arr=1 / (1 + z_tab),
        lk_arr=np.log(k_tab),
        pk_arr=np.log(np.asarray(cosmo.linear_matter_power(k_tab, 1 / (1 + z_tab)))),
        is_logp=True,
    )
    bias = 1.5 * np.ones_like(Z)
    theirs = ccl.NumberCountsTracer(cc, has_rsd=True, dndz=(Z, NZ_LENS), bias=(Z, bias))
    ell = np.array([20.0, 50.0, 100.0, 200.0])
    exact = ccl.angular_cl(
        cc, theirs, theirs, ell, p_of_k_a=pk, p_of_k_a_lin=pk, l_limber=1000, non_limber_integration_method="FKEM"
    )
    ours = bp.NumberCounts(Z, NZ_LENS, bias, rsd=True)
    assert np.max(np.abs(np.asarray(bp.angular_cl(cosmo, ours, ours, ell, nonlinear=False)) / exact - 1)) < 5e-3


def test_angular_correlations():
    # against the integer-ell sum with a cubic spline of ln C_ell, to theta from 1 arcmin to 5 degrees. boltzemu
    # interpolates C_ell as CCL does (Akima's method on C_ell itself), which differs where xi is small against its
    # largest value (xi- at 5 degrees, 2e-4 of it): there the measure is the error over the largest value

    cosmo = cosmology()
    tracers = [bp.NumberCounts(Z, NZ_LENS, 1.5 * np.ones_like(Z)), bp.WeakLensing(Z, NZ_SOURCE)]
    ell = np.unique(np.geomspace(2, 1e5, 400).astype(int)).astype(float)
    cl = np.asarray(bp.angular_cl_matrix(cosmo, tracers, ell))
    theta = np.array([1 / 60, 1 / 6, 1.0, 5.0])
    every = np.arange(2, 100001, dtype=float)
    for kind, (i, j), order in [("NN", (0, 0), 0), ("NG", (0, 1), 2), ("GG+", (1, 1), 0), ("GG-", (1, 1), 4)]:
        c_every = np.exp(CubicSpline(np.log(ell), np.log(cl[i, j]))(np.log(every)))
        reference = np.array([np.sum(every / (2 * np.pi) * c_every * jv(order, every * np.radians(t))) for t in theta])
        mine = np.asarray(correlations.angular_correlation(ell, cl[i, j], theta, kind))
        large = np.abs(reference) > 1e-2 * np.abs(reference).max()
        assert np.max(np.abs(mine[large] / reference[large] - 1)) < 1e-3
        assert np.max(np.abs(mine - reference)) < 1e-4 * np.abs(reference).max()


def test_3d_correlations():
    # FFTLog against a brute-force integral of the linear spectrum on fine grids

    cosmo = cosmology()
    k = np.concatenate([np.logspace(-5, -1, 4000), np.arange(0.1, 300, 2e-4)[1:]])
    p = np.asarray(cosmo.linear_matter_power(k, 1.0))
    r = np.array([1.0, 10.0, 50.0, 100.0])
    beta = 0.5
    factors = {0: 1 + 2 * beta / 3 + beta**2 / 5, 2: 4 * beta / 3 + 4 * beta**2 / 7, 4: 8 * beta**2 / 35}
    for order in (0, 2, 4):
        reference = (
            factors[order]
            * (-1) ** (order // 2)
            * np.array([np.trapezoid(k**2 / (2 * np.pi**2) * p * spherical_jn(order, k * ri), k) for ri in r])
        )
        mine = np.asarray(correlations.correlation_multipole(cosmo, r, 1.0, beta, order, nonlinear=False))[0]
        assert np.max(np.abs(mine / reference - 1)) < 1e-3
    assert np.allclose(
        correlations.correlation_3d(cosmo, r, 1.0, nonlinear=False)[0],
        correlations.correlation_multipole(cosmo, r, 1.0, 0.0, 0, nonlinear=False)[0],
    )


def test_gaussian_covariance():
    # one tracer, one bin: Var(C_ell) = 2 (C + N)^2 / ((2 ell + 1) Delta ell f_sky)
    cl = jnp.array([[[2.0, 3.0]]])
    cov = covariances.gaussian_covariance(cl, jnp.array([1.0]), jnp.array([10.0, 20.0]), jnp.array([5.0, 5.0]), 0.5)
    assert np.allclose(np.diag(cov), [2 * 9 / (21 * 5 * 0.5), 2 * 16 / (41 * 5 * 0.5)]) and cov[0, 1] == 0
    # two tracers: the cross pair's variance is (C11 + N1)(C22 + N2) + C12^2, times the mode factor
    cl = jnp.array([[[2.0], [0.5]], [[0.5], [3.0]]])
    cov = covariances.gaussian_covariance(cl, jnp.array([1.0, 0.0]), jnp.array([10.0]), jnp.array([1.0]), 1.0)
    assert np.isclose(cov[1, 1], (3.0 * 3.0 + 0.25) / 21) and cov.shape == (3, 3)
    assert np.allclose(cov, cov.T) and np.all(np.linalg.eigvalsh(np.asarray(cov)) > 0)
    # three tracers, two bins: each element from the formula
    rng = np.random.default_rng(0)
    cl = rng.uniform(size=(3, 3, 2))
    cl = cl + np.swapaxes(cl, 0, 1)
    noise, ell, width, f_sky = np.array([0.1, 0.2, 0.3]), np.array([10.0, 20.0]), np.array([5.0, 8.0]), 0.3
    total = cl + np.eye(3)[:, :, None] * noise[:, None, None]
    expected = np.zeros((12, 12))
    for i, (a, b) in enumerate(covariances.pairs(3)):
        for j, (c, d) in enumerate(covariances.pairs(3)):
            for m in range(2):
                modes = (2 * ell[m] + 1) * width[m] * f_sky
                value = total[a, c, m] * total[b, d, m] + total[a, d, m] * total[b, c, m]
                expected[2 * i + m, 2 * j + m] = value / modes
    assert np.allclose(covariances.gaussian_covariance(cl, noise, ell, width, f_sky), expected, rtol=1e-13, atol=0)


@pytest.mark.slow
def test_derivatives():
    # d C_ell / d parameter: automatic differentiation (under jit) against finite differences
    ell = np.geomspace(20, 2000, 8)

    def data(omega_cdm, bias, a_ia, wa):
        cosmo = bp.Cosmology(
            omega_cdm=omega_cdm,
            omega_b=0.0224,
            h=H,
            n_s=0.965,
            sigma8=0.81,
            m_nu=0.15,
            w0=-0.9,
            wa=wa,
            transfer_function="emulator",
        )
        tracers = [
            bp.NumberCounts(Z, NZ_LENS, bias * jnp.ones_like(Z), rsd=True),
            bp.WeakLensing(Z, NZ_SOURCE, a_ia * jnp.ones_like(Z)),
        ]
        return covariances.data_vector(bp.angular_cl_matrix(cosmo, tracers, ell))

    x = (0.12, 1.5, 0.5, -0.5)
    jacobian = jax.jit(jax.jacfwd(data, argnums=(0, 1, 2, 3)))(*x)
    f = jax.jit(data)
    for i in range(4):
        step = 1e-4 * max(abs(x[i]), 0.1)
        up, down = list(x), list(x)
        up[i] += step
        down[i] -= step
        fd = (np.asarray(f(*up)) - np.asarray(f(*down))) / (2 * step)
        assert np.max(np.abs(np.asarray(jacobian[i]) - fd)) < 1e-5 * np.max(np.abs(fd))


@pytest.mark.slow
def test_halofit_at_many_redshifts_interpolates_its_scale():
    # an angular spectrum asks for hundreds of redshifts: the nonlinear scale is found at HALOFIT.redshift_nodes of
    # them and interpolated, within 1e-3 % of finding it at each
    from boltzemu.constants import HALOFIT, LIMBER  # noqa: PLC0415

    k = jnp.logspace(-4, 1, 200)
    for extra in ({}, {"m_nu": 0.15, "w0": -0.9, "wa": -0.4}):
        cosmo = cosmology(**extra)
        z = jnp.linspace(LIMBER.z_min, 3.0, 4 * HALOFIT.direct_redshifts)
        many = np.asarray(halofit.nonlinear_power(cosmo, k, z))
        step = HALOFIT.direct_redshifts
        parts = [halofit.nonlinear_power(cosmo, k, z[i : i + step]) for i in range(0, len(z), step)]
        each = np.concatenate([np.asarray(p) for p in parts])
        assert np.max(np.abs(many / each - 1)) < 1e-5
