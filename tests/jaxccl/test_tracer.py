"""The generic Tracer (CCL's Tracer and add_tracer): against pyccl's own, given the same kernels, transfer functions
and linear spectrum; against boltzemu's shipped tracers built the same way; and through jit, grad and the exact
integral. The second derivative of the Bessel functions (der_bessel = 2) is judged by the exact integral, not by CCL:
CCL's Limber form of it is an order of magnitude low (test_rsd_limber_against_exact)."""

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import boltzemu as bp

warnings.filterwarnings("ignore")
Z = np.linspace(0.01, 2.0, 200)
NZ = np.exp(-0.5 * ((Z - 0.8) / 0.2) ** 2)
ELL = np.geomspace(10, 2000, 15)
A = 1 / (1 + Z[::-1])  # increasing scale factors
LN_K = np.linspace(np.log(1e-4), np.log(50), 300)


def cosmology(h=0.67):
    return bp.Cosmology(omega_cdm=0.12, omega_b=0.0224, h=h, n_s=0.965, sigma8=0.81)  # Eisenstein & Hu


def percent(x, y):
    return 100 * np.abs(np.asarray(x) / np.asarray(y) - 1)


@pytest.fixture(scope="module")
def setup():
    ccl = pytest.importorskip("pyccl")
    cosmo = cosmology()
    c = bp.to_ccl(cosmo)
    density = tuple(np.asarray(v) for v in bp.get_density_kernel(cosmo, dndz=(Z, NZ)))
    lensing = tuple(np.asarray(v) for v in bp.get_lensing_kernel(cosmo, dndz=(Z, NZ)))
    return ccl, cosmo, c, density, lensing


def both(setup, **term):
    """The same term in boltzemu and in pyccl, and their linear C_ell."""
    ccl, cosmo, c, *_ = setup
    mine = bp.Tracer().add_tracer(cosmo, **term)
    theirs = ccl.Tracer()
    theirs.add_tracer(c, **term)
    return (
        bp.angular_cl(cosmo, mine, mine, ELL, nonlinear=False),
        ccl.angular_cl(c, theirs, theirs, ELL, p_of_k_a=c.get_linear_power()),
    )


def test_against_ccl(setup):
    _, _, _, density, lensing = setup
    k = np.exp(LN_K)
    a_grid = np.linspace(0.2, 1.0, 40)
    cases = {
        "transfer_a": dict(kernel=density, transfer_a=(A, (1 + Z)[::-1])),
        "transfer_k": dict(kernel=density, transfer_k=(LN_K, np.exp(-((k / 0.3) ** 2)) + 0.2)),
        "transfer_ka": dict(
            kernel=density,
            transfer_ka=(a_grid, LN_K, np.exp(-((k[None] / (0.3 * a_grid[:, None])) ** 2)) + a_grid[:, None]),
        ),
        "lensing, der_bessel=-1": dict(kernel=lensing, der_bessel=-1, der_angles=2),
        "der_angles=1": dict(kernel=lensing, der_bessel=-1, der_angles=1),
        "is_logt": dict(kernel=density, transfer_a=(A, np.log(1 + Z)[::-1]), is_logt=True),
    }
    for name, term in cases.items():
        mine, theirs = both(setup, **term)
        assert percent(mine, theirs).max() < 0.15, name


def test_first_derivative_against_ccl(setup):
    """der_bessel = 1: the same Limber form as CCL's (j_ell and j_(ell+1)); within 0.3% to ell = 2000."""
    _, cosmo, _, density, _ = setup
    rate = np.asarray(bp.growth_rate(cosmo, A))
    mine, theirs = both(setup, kernel=density, transfer_a=(A, -rate), der_bessel=1)
    assert percent(mine, theirs).max() < 0.3


def test_reproduces_shipped_tracers(setup):
    """Counts with RSD and shear, built term by term as CCL builds them, give boltzemu's own tracers' C_ell."""
    _, cosmo, _, density, lensing = setup
    rate = np.asarray(bp.growth_rate(cosmo, A))
    counts = (
        bp.Tracer()
        .add_tracer(cosmo, kernel=density, transfer_a=(A, (1 + Z)[::-1]))
        .add_tracer(cosmo, kernel=density, transfer_a=(A, -rate), der_bessel=2)
    )
    shipped = bp.NumberCountsTracer(cosmo, dndz=(Z, NZ), bias=(Z, 1 + Z), has_rsd=True)
    assert (
        percent(
            bp.angular_cl(cosmo, counts, counts, ELL, nonlinear=False),
            bp.angular_cl(cosmo, shipped, shipped, ELL, nonlinear=False),
        ).max()
        < 0.01
    )
    shear = bp.Tracer().add_tracer(cosmo, kernel=lensing, der_bessel=-1, der_angles=2)
    shipped = bp.WeakLensingTracer(cosmo, dndz=(Z, NZ))
    cross = bp.angular_cl(cosmo, counts, shear, ELL)
    assert percent(bp.angular_cl(cosmo, shear, shear, ELL), bp.angular_cl(cosmo, shipped, shipped, ELL)).max() < 0.01
    assert (
        percent(
            cross,
            bp.angular_cl(
                cosmo, bp.NumberCountsTracer(cosmo, dndz=(Z, NZ), bias=(Z, 1 + Z), has_rsd=True), shipped, ELL
            ),
        ).max()
        < 0.01
    )


def test_rsd_limber_against_exact(setup):
    """Redshift-space distortions alone: boltzemu's Limber form is within 3% of the exact integral at ell >= 100,
    and the exact integral agrees with CCL's (FKEM) to 0.4%; CCL's Limber form is about 12 times too low."""
    ccl, cosmo, c, *_ = setup
    tiny = np.full_like(Z, 1e-6)  # CCL's FKEM refuses a zero bias
    ell = np.array([100.0, 200.0])
    mine = bp.NumberCountsTracer(cosmo, dndz=(Z, NZ), bias=(Z, tiny), has_rsd=True)
    theirs = ccl.NumberCountsTracer(c, dndz=(Z, NZ), bias=(Z, tiny), has_rsd=True)
    linear = c.get_linear_power()
    exact = np.asarray(bp.angular_cl(cosmo, mine, mine, ell, nonlinear=False, l_limber=250))
    assert percent(bp.angular_cl(cosmo, mine, mine, ell, nonlinear=False), exact).max() < 3.5
    assert (
        percent(exact, ccl.angular_cl(c, theirs, theirs, ell, p_of_k_a=linear, p_of_k_a_lin=linear, l_limber=250)).max()
        < 0.4
    )
    assert np.all(ccl.angular_cl(c, theirs, theirs, ell, p_of_k_a=linear) / exact < 0.1)


def test_exact_integral(setup):
    """Without Limber, a tracer of one's own gives the shipped tracer's exact C_ell, also through a term of k."""
    _, cosmo, _, density, _ = setup
    ell = np.array([5.0, 20.0, 60.0])
    mine = bp.Tracer().add_tracer(cosmo, kernel=density, transfer_a=(A, (1 + Z)[::-1]))
    shipped = bp.NumberCountsTracer(cosmo, dndz=(Z, NZ), bias=(Z, 1 + Z), has_rsd=False)
    assert (
        percent(
            bp.angular_cl(cosmo, mine, mine, ell, l_limber=100),
            bp.angular_cl(cosmo, shipped, shipped, ell, l_limber=100),
        ).max()
        < 0.05
    )
    # a term of k (here T = 1) goes through CCL's approximation, exact for a transfer that separates in k and a
    plain = bp.Tracer().add_tracer(cosmo, kernel=density)
    k_dependent = bp.Tracer().add_tracer(cosmo, kernel=density, transfer_k=(LN_K, np.ones_like(LN_K)))
    assert (
        percent(
            bp.angular_cl(cosmo, k_dependent, k_dependent, ell, l_limber=100),
            bp.angular_cl(cosmo, plain, plain, ell, l_limber=100),
        ).max()
        < 1e-10
    )


def test_jit_and_grad():
    """A Tracer is a pytree: it passes through jit, and derivatives reach the cosmology and the kernel itself."""
    z = jnp.asarray(Z)

    def cl(h, amplitude):
        cosmo = cosmology(h)
        chi, w = bp.get_density_kernel(cosmo, dndz=(Z, NZ))
        tracer = bp.Tracer().add_tracer(cosmo, kernel=(chi, amplitude * w), transfer_a=(A, (1 + z)[::-1]))
        return bp.angular_cl(cosmo, tracer, tracer, ELL[:3])

    values = cl(0.67, 1.0)
    d_amplitude = jax.jacfwd(cl, argnums=1)(0.67, 1.0)
    assert np.allclose(d_amplitude, 2 * values, rtol=1e-10, atol=0)  # C_ell is quadratic in the kernel
    step = 1e-4
    numeric = (cl(0.67 + step, 1.0) - cl(0.67 - step, 1.0)) / (2 * step)
    assert np.allclose(jax.jacfwd(cl)(0.67, 1.0), numeric, rtol=1e-4, atol=0)
    cosmo = cosmology()
    tracer = bp.Tracer().add_tracer(cosmo, kernel=bp.get_density_kernel(cosmo, dndz=(Z, NZ)))
    jitted = jax.jit(lambda t: bp.angular_cl(cosmo, t, t, ELL[:3]))
    assert np.allclose(jitted(tracer), bp.angular_cl(cosmo, tracer, tracer, ELL[:3]), rtol=1e-12, atol=0)


def test_accessors(setup):
    ccl, cosmo, c, density, _ = setup
    term = dict(kernel=density, transfer_k=(LN_K, np.exp(-np.exp(LN_K))), der_bessel=-1, der_angles=2)
    mine = bp.Tracer().add_tracer(cosmo, **term)
    theirs = ccl.Tracer()
    theirs.add_tracer(c, **term)
    chi = np.linspace(100, 4000, 7)
    assert np.allclose(mine.get_kernel(chi), theirs.get_kernel(chi), rtol=1e-3, atol=0)
    assert np.allclose(mine.get_f_ell(ELL), theirs.get_f_ell(ELL), rtol=1e-5, atol=0)  # ours: the exact product
    assert np.allclose(mine.get_transfer(LN_K[::30], 0.5), theirs.get_transfer(LN_K[::30], 0.5), rtol=1e-6, atol=0)
    assert list(mine.get_bessel_derivative()) == list(theirs.get_bessel_derivative())
    assert list(mine.get_angles_derivative()) == list(theirs.get_angles_derivative())
    power_law = bp.Tracer.from_z_power(cosmo, A=2.0, alpha=1.5, z_min=0.1, z_max=4.0)
    assert power_law == bp.ZPower(amplitude=2.0, alpha=1.5, z_min=0.1, z_max=4.0)
    with pytest.raises(ValueError):
        bp.Tracer().add_tracer(cosmo, kernel=density, der_bessel=3)


def test_number_counts_without_density():
    # CCL's bias=None: a tracer of redshift-space distortions or magnification alone. A spectrum is linear in each
    # tracer, so the full tracer is the sum of its parts
    cosmo = cosmology()
    s = 0.4 * np.ones_like(Z)
    parts = [
        bp.NumberCountsTracer(cosmo, dndz=(Z, NZ), bias=(Z, 1.5 * np.ones_like(Z)), has_rsd=False),
        bp.NumberCountsTracer(cosmo, dndz=(Z, NZ), bias=None, has_rsd=True),
        bp.NumberCountsTracer(cosmo, dndz=(Z, NZ), bias=None, mag_bias=(Z, s), has_rsd=False),
    ]
    full = bp.NumberCountsTracer(cosmo, dndz=(Z, NZ), bias=(Z, 1.5 * np.ones_like(Z)), mag_bias=(Z, s), has_rsd=True)
    shear = bp.WeakLensingTracer(cosmo, dndz=(Z, NZ))
    total = sum(np.asarray(bp.angular_cl(cosmo, part, shear, ELL)) for part in parts)
    assert np.allclose(bp.angular_cl(cosmo, full, shear, ELL), total, rtol=1e-10, atol=0)
    with pytest.raises(ValueError, match="at least one"):
        bp.NumberCountsTracer(cosmo, dndz=(Z, NZ), bias=None, has_rsd=False)
