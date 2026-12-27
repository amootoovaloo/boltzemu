"""Angular power spectra without the Limber approximation: against a brute-force integral over scipy's spherical
Bessel functions (with massive neutrinos, whose growth depends on k), against CCL's FKEM, and their options."""

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import spherical_jn

import boltzemu as bp
from boltzemu.constants import PHYSICS
from boltzemu.jaxccl import cells, halos

warnings.filterwarnings("ignore")
H = 0.67
Z = np.linspace(0, 3, 600)
ONES = np.ones_like(Z)
N_LENS = np.where(Z > 0.26, np.exp(-0.5 * ((Z - 0.5) / 0.06) ** 2), 0.0)
N_SOURCE = np.where(Z > 0.2, np.exp(-0.5 * ((Z - 1.0) / 0.2) ** 2), 0.0)


def cosmology(sigma8=0.81, **kw):
    return bp.Cosmology(
        omega_cdm=0.12, omega_b=0.0224, h=H, n_s=0.965, sigma8=sigma8, transfer_function="emulator", **kw
    )


def brute_force(cosmo, ell):
    """C_ell of counts x counts, counts x shear and shear x shear at one ell, from the definition: dense grids of
    distance (~ 2 Mpc) and wavenumber, counts with bias 1.5, magnification s = 0.4 and redshift-space distortions."""
    z = np.linspace(1e-3, 2.0, 2501)
    k = np.unique(np.concatenate([np.geomspace(1e-5, 2e-3, 120), np.arange(2e-3, 0.25, 2.5e-4)]))
    a = 1 / (1 + z)
    chi = np.asarray(bp.comoving_radial_distance(cosmo, a))
    hubble = np.asarray(cosmo.H0 * bp.h_over_h0(cosmo, a))
    omega_m = float(cosmo.omega_m + cosmo.expansion.omega_nu(1.0))
    root = {
        s: np.sqrt(
            np.asarray(
                jnp.concatenate(
                    [cosmo.with_matter(s).linear_matter_power(k, 1 / (1 + part)) for part in np.array_split(z, 10)]
                )
            )
        )
        for s in ("cb", "total")
    }

    def distribution(n):
        values = np.interp(z, Z, n)
        return values / np.trapezoid(values, z)

    def lensing(weight):
        def beyond(w):
            steps = np.concatenate([[0.0], np.cumsum(0.5 * (w[1:] + w[:-1]) * np.diff(z))])
            return steps[-1] - steps

        return 1.5 * float(cosmo.H0) ** 2 * omega_m * chi / a * (beyond(weight) - chi * beyond(weight / chi))

    x = np.outer(chi, k)
    j, after = spherical_jn(ell, x), spherical_jn(ell + 1, x)
    second = (ell * (ell - 1) / x**2 - 1) * j + 2 / x * after

    def delta(kernel, bessel, species):
        return np.trapezoid(kernel[:, None] * bessel * root[species], chi, axis=0)

    n, rate = distribution(N_LENS), np.asarray(bp.growth_rate(cosmo, a))
    counts = (
        delta(1.5 * n * hubble, j, cosmo.matter)
        - delta(rate * n * hubble, second, cosmo.matter)  # galaxies
        + ell * (ell + 1) * delta(lensing(n * (5 * 0.4 - 2)), j / x**2, "total")
    )
    shear = np.sqrt((ell + 2) * (ell + 1) * ell * (ell - 1)) * delta(lensing(distribution(N_SOURCE)), j / x**2, "total")
    return [
        2 / np.pi * np.trapezoid(k**2 * one * two, k)
        for one, two in ((counts, counts), (counts, shear), (shear, shear))
    ]


@pytest.mark.slow
def test_against_brute_force():
    cosmo = cosmology(m_nu=0.3)
    tracers = [bp.NumberCounts(Z, N_LENS, 1.5 * ONES, 0.4 * ONES, rsd=True), bp.WeakLensing(Z, N_SOURCE)]
    ell = np.array([2.0, 20.0])
    cl = np.asarray(cells.angular_cl_matrix(cosmo, tracers, ell, nonlinear=False, l_limber=100))
    limber = np.asarray(cells.angular_cl_matrix(cosmo, tracers, ell, nonlinear=False))
    assert abs(limber[0, 0, 0] / cl[0, 0, 0] - 1) > 0.3  # Limber fails at ell = 2
    for i, value in enumerate(ell):
        expected = brute_force(cosmo, int(value))
        assert np.allclose([cl[0, 0, i], cl[0, 1, i], cl[1, 1, i]], expected, rtol=2e-3, atol=0), value


@pytest.mark.slow
def test_against_ccl():
    # CCL from ell = 5: at ell = 2 its lensing kernels are off (shear 6%, CMB lensing 28% from brute force)
    ccl = pytest.importorskip("pyccl")
    cosmo = cosmology()
    cc = ccl.Cosmology(
        Omega_c=0.12 / H**2,
        Omega_b=0.0224 / H**2,
        h=H,
        n_s=0.965,
        sigma8=0.81,
        T_CMB=PHYSICS.t_cmb,
        Neff=PHYSICS.n_eff,
        transfer_function="eisenstein_hu",
    )
    z, k = np.linspace(0, 10, 300)[::-1], np.logspace(-5, 3, 600)

    def table(p):
        return ccl.Pk2D(a_arr=1 / (1 + z), lk_arr=np.log(k), pk_arr=np.log(np.asarray(p)), is_logp=True)

    linear, nonlinear = (
        table(cosmo.linear_matter_power(k, 1 / (1 + z))),
        table(cosmo.nonlin_matter_power(k, 1 / (1 + z))),
    )

    def tracers(module, c):
        return dict(
            counts=module.NumberCountsTracer(c, dndz=(Z, N_LENS), bias=(Z, ONES), has_rsd=True),
            shear=module.WeakLensingTracer(c, dndz=(Z, N_SOURCE), ia_bias=(Z, ONES)),
            kappa=module.CMBLensingTracer(c, z_source=1100.0),
            y=module.tSZTracer(c, z_max=3.0),
        )

    ours, theirs = tracers(bp, cosmo), tracers(ccl, cc)
    ell = np.array([5.0, 10.0, 30.0, 80.0, 150.0])  # the last beyond l_limber
    for one, two in (
        ("counts", "counts"),
        ("counts", "shear"),
        ("shear", "shear"),
        ("counts", "kappa"),
        ("kappa", "kappa"),
        ("counts", "y"),
    ):
        expected = ccl.angular_cl(
            cc,
            theirs[one],
            theirs[two],
            ell,
            p_of_k_a=nonlinear,
            p_of_k_a_lin=linear,
            l_limber=100,
            fkem_Nchi=4000,
            fkem_chi_min=0.45,
        )
        assert np.allclose(bp.angular_cl(cosmo, ours[one], ours[two], ell, l_limber=100), expected, rtol=2e-3, atol=0)


@pytest.mark.slow
def test_curved_universes_and_tracers_of_ones_own_against_ccl():
    # as CCL: j_ell(k chi) in a curved universe, CCL's approximation for a transfer of k and a, and der_bessel = 1
    ccl = pytest.importorskip("pyccl")
    ell = np.array([5.0, 10.0, 30.0, 80.0])
    z, k = np.linspace(0, 10, 300)[::-1], np.logspace(-5, 3, 600)

    def both(omega_k):
        cosmo = cosmology(Omega_k=omega_k)
        cc = ccl.Cosmology(
            Omega_c=0.12 / H**2,
            Omega_b=0.0224 / H**2,
            h=H,
            n_s=0.965,
            sigma8=0.81,
            Omega_k=omega_k,
            T_CMB=PHYSICS.t_cmb,
            Neff=PHYSICS.n_eff,
            transfer_function="eisenstein_hu",
        )

        def table(p):
            return ccl.Pk2D(a_arr=1 / (1 + z), lk_arr=np.log(k), pk_arr=np.log(np.asarray(p)), is_logp=True)

        spectra = dict(
            p_of_k_a_lin=table(cosmo.linear_matter_power(k, 1 / (1 + z))),
            p_of_k_a=table(cosmo.nonlin_matter_power(k, 1 / (1 + z))),
        )
        return cosmo, cc, spectra

    def percent(cosmo, cc, spectra, ours, theirs):
        expected = ccl.angular_cl(cc, theirs, theirs, ell, l_limber=100, fkem_Nchi=4000, fkem_chi_min=0.45, **spectra)
        return 100 * np.max(np.abs(np.asarray(bp.angular_cl(cosmo, ours, ours, ell, l_limber=100)) / expected - 1))

    cosmo, cc, spectra = both(0.05)
    counts = (bp.NumberCountsTracer, ccl.NumberCountsTracer)
    assert (
        percent(
            cosmo,
            cc,
            spectra,
            *(t(c, dndz=(Z, N_LENS), bias=(Z, ONES), has_rsd=False) for t, c in zip(counts, (cosmo, cc))),
        )
        < 0.05
    )
    # shear carries boltzemu's k^2 / (k^2 - 3K) of the curved Poisson equation, which CCL leaves out: 0.1% in Limber
    shear = (bp.WeakLensingTracer, ccl.WeakLensingTracer)
    assert percent(cosmo, cc, spectra, *(t(c, dndz=(Z, N_SOURCE)) for t, c in zip(shear, (cosmo, cc)))) < 0.3

    cosmo, cc, spectra = both(0.0)
    a = 1 / (1 + Z)
    hubble = np.asarray(cosmo.H0 * bp.h_over_h0(cosmo, a))
    kernel = (np.asarray(bp.comoving_radial_distance(cosmo, a)), N_LENS / np.trapezoid(N_LENS, Z) * hubble)
    ln_k, a_arr = np.log(np.logspace(-5, 3, 400)), np.linspace(0.2, 1.0, 40)
    for extra in (
        dict(transfer_k=(ln_k, np.exp(-((np.exp(ln_k) / 0.3) ** 2)))),
        dict(transfer_ka=(a_arr, ln_k, 1 / (1 + (np.exp(ln_k)[None, :] / 0.05) ** 2 * a_arr[:, None] ** 2))),
        dict(der_bessel=1),
    ):
        theirs = ccl.Tracer()
        theirs.add_tracer(cc, kernel=kernel, **extra)
        assert percent(cosmo, cc, spectra, bp.Tracer().add_tracer(cosmo, kernel=kernel, **extra), theirs) < 0.1


@pytest.mark.slow
def test_options():
    cosmo = cosmology()
    counts = bp.NumberCounts(Z, N_LENS, ONES, rsd=True)
    ell = np.array([10.0, 100.0, 300.0])
    limber, exact = (np.asarray(bp.angular_cl(cosmo, counts, counts, ell, l_limber=limit)) for limit in (-1, 100))
    assert exact[0] != limber[0] and exact[2] == limber[2] and abs(exact[1] / limber[1] - 1) < 5e-3
    # a spectrum of one's own: its two-halo term is the linear part, and the one-halo term stays with Limber
    hmc = halos.HMCalculator(
        mass_function=halos.MassFuncTinker08(), halo_bias=halos.HaloBiasTinker10(), mass_def="200m"
    )
    nfw = halos.HaloProfileNFW(mass_def="200m", concentration=halos.ConcentrationDuffy08(mass_def="200m"))
    grids = dict(lk_arr=np.log(np.logspace(-4, 2, 60)), a_arr=np.linspace(0.4, 1, 10))
    full, two = (halos.halomod_Pk2D(cosmo, hmc, nfw, get_1h=one, **grids) for one in (True, False))
    cl = bp.angular_cl(cosmo, counts, counts, ell, p_of_k_a=full, p_of_k_a_lin=two, l_limber=100)
    parts = (
        bp.angular_cl(cosmo, counts, counts, ell, p_of_k_a=two, p_of_k_a_lin=two, l_limber=100)
        + bp.angular_cl(cosmo, counts, counts, ell, p_of_k_a=full)
        - bp.angular_cl(cosmo, counts, counts, ell, p_of_k_a=two)
    )
    assert np.allclose(cl, parts, rtol=1e-10, atol=0)
    matter = bp.angular_cl(
        cosmo,
        counts,
        counts,
        ell,
        p_of_k_a=lambda k, a, c: c.nonlin_matter_power(k, a),
        p_of_k_a_lin="delta_matter:delta_matter",
        l_limber=100,
    )
    assert np.allclose(matter, exact, rtol=1e-10, atol=0)
    with pytest.raises(ValueError, match="p_of_k_a_lin"):
        bp.angular_cl(cosmo, counts, counts, ell, p_of_k_a=full, l_limber=100)
    with pytest.raises(ValueError, match="traced"):
        jax.jit(lambda x: bp.angular_cl(cosmo, counts, counts, x, l_limber=100))(ell)
    # CCL's l_limber="auto": the exact integral up to the first multipole where Limber is within limber_max_error
    auto, meta = bp.angular_cl(cosmo, counts, counts, ell, l_limber="auto", limber_max_error=0.01, return_meta=True)
    switch = meta["l_limber"]
    assert switch in ell and np.allclose(np.asarray(auto)[ell > switch], limber[ell > switch], rtol=1e-12, atol=0)
    # CCL's boundary: the exact integral up to the first multipole at or above l_limber, included
    _, meta = bp.angular_cl(cosmo, counts, counts, ell, l_limber=50, return_meta=True)
    assert meta == {"l_limber": 100.0}


@pytest.mark.slow
def test_derivatives_with_ccl_named_tracers_inside_jit():
    ell = np.array([2.0, 10.0, 50.0])

    @jax.jit
    def cl(p):
        cosmo = cosmology(p[0], m_nu=p[1])
        counts = bp.NumberCountsTracer(cosmo, dndz=(Z, N_LENS), bias=(Z, p[2] * ONES), has_rsd=True)
        return bp.angular_cl(cosmo, counts, bp.WeakLensingTracer(cosmo, dndz=(Z, N_SOURCE)), ell, l_limber=100)

    p = jnp.array([0.81, 0.15, 1.5])
    exact = np.asarray(jax.jit(jax.jacfwd(cl))(p))
    for i in range(3):
        step = jnp.zeros(3).at[i].set(1e-3)
        assert np.allclose(exact[:, i], (cl(p + step) - cl(p - step)) / 2e-3, rtol=1e-3, atol=0)
