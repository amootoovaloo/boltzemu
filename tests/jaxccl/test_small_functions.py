"""CCL's smaller functions: densities of each species, the critical surface density, sigma_V and k_NL, the
unnormalised growth, the radial kernels and the redshift-space correlation functions, against CCL."""

import warnings

import jax
import numpy as np
import pytest

import boltzemu as bp
from boltzemu.constants import PHYSICS

warnings.filterwarnings("ignore")
H = 0.67
EXTENDED = dict(m_nu=0.15, w0=-0.9, wa=-0.5)
Z = np.linspace(0, 3, 600)
NZ = np.exp(-0.5 * ((Z - 1.0) / 0.2) ** 2)


@pytest.fixture(scope="module")
def setup():
    ccl = pytest.importorskip("pyccl")
    cosmo = bp.Cosmology(omega_cdm=0.12, omega_b=0.0224, h=H, n_s=0.965, sigma8=0.81, transfer_function="emulator",
                         growth="ode", n_massive_nu=3, matter="total", **EXTENDED)
    # CCL with boltzemu's neutrino temperature (CLASS's), so that the neutrino densities are the same
    common = dict(Omega_c=0.12 / H**2, Omega_b=0.0224 / H**2, h=H, n_s=0.965, sigma8=0.81, T_CMB=PHYSICS.t_cmb,
                  Neff=PHYSICS.n_eff,
                  mass_split="equal", T_ncdm=PHYSICS.neutrino_temperature_ratio, **EXTENDED)
    cc = ccl.Cosmology(transfer_function="eisenstein_hu", **common)
    a, k = np.linspace(1 / 11, 1, 60), np.logspace(-4.5, 2.5, 800)
    spectra = {"pk_linear": cosmo.linear_matter_power, "pk_nonlin": cosmo.nonlin_matter_power}
    calc = ccl.CosmologyCalculator(**common, **{name: {"a": a, "k": k, "delta_matter:delta_matter":
                                                       np.asarray(f(k, a))} for name, f in spectra.items()})
    return ccl, cosmo, cc, calc


def test_densities_against_ccl(setup):
    ccl, cosmo, cc, _ = setup
    a = np.array([1.0, 0.7, 0.4, 0.1, 1e-3])
    for species in ("matter", "dark_energy", "radiation", "neutrinos_massive", "critical"):
        assert np.allclose(bp.omega_x(cosmo, a, species), ccl.omega_x(cc, a, species), rtol=1e-6, atol=0), species
        assert np.allclose(bp.rho_x(cosmo, a, species), ccl.rho_x(cc, a, species), rtol=1e-6, atol=0), species
        assert np.allclose(bp.rho_x(cosmo, a, species, is_comoving=True),
                           ccl.rho_x(cc, a, species, is_comoving=True), rtol=1e-6, atol=0), species
    # three massive species with N_eff = 3.044: no massless neutrinos left, in both codes
    assert np.allclose(bp.omega_x(cosmo, a, "neutrinos_rel"), 0.0, atol=1e-12)
    assert np.allclose(ccl.omega_x(cc, a, "neutrinos_rel"), 0.0, atol=1e-12)
    assert np.allclose(bp.omega_x(cosmo, a, "curvature"), 0.0)
    with pytest.raises(ValueError, match="species"):
        bp.omega_x(cosmo, a, "photons")


def test_massless_neutrinos_against_ccl():
    ccl = pytest.importorskip("pyccl")
    cosmo = bp.Cosmology(omega_cdm=0.12, omega_b=0.0224, h=H, n_s=0.965, sigma8=0.81)
    cc = ccl.Cosmology(Omega_c=0.12 / H**2, Omega_b=0.0224 / H**2, h=H, n_s=0.965, sigma8=0.81, T_CMB=PHYSICS.t_cmb,
                       Neff=PHYSICS.n_eff,
                       transfer_function="eisenstein_hu")
    a = np.array([1.0, 0.1, 1e-3])
    assert np.allclose(bp.omega_x(cosmo, a, "neutrinos_rel"), ccl.omega_x(cc, a, "neutrinos_rel"), rtol=1e-6, atol=0)


def test_lensing_geometry_against_ccl(setup):
    ccl, cosmo, cc, _ = setup
    sources = np.array([0.5, 0.4, 0.3])
    assert np.allclose(bp.angular_diameter_distance(cosmo, 0.8, sources),
                       ccl.angular_diameter_distance(cc, 0.8, sources), rtol=1e-5, atol=0)
    assert np.allclose(bp.sigma_critical(cosmo, a_lens=0.8, a_source=sources),
                       ccl.sigma_critical(cc, a_lens=0.8, a_source=sources), rtol=1e-5, atol=0)


def test_displacement_and_growth_against_ccl(setup):
    ccl, cosmo, cc, calc = setup
    radius = np.array([1.0, 8.0, 30.0])
    for a in (1.0, 0.5):
        assert np.allclose(bp.sigmaV(cosmo, radius, a), ccl.sigmaV(calc, radius, a), rtol=5e-5, atol=0)
        assert np.isclose(bp.kNL(cosmo, a), ccl.kNL(calc, a), rtol=5e-5)
    # CCL's unnormalised growth is its normalised one times a constant of its own: compare shapes; boltzemu's
    # is normalised to D = a deep in matter domination
    lcdm = bp.Cosmology(omega_cdm=0.12, omega_b=0.0224, h=H, n_s=0.965, sigma8=0.81, growth="ode")
    lcdm_c = ccl.Cosmology(Omega_c=0.12 / H**2, Omega_b=0.0224 / H**2, h=H, n_s=0.965, sigma8=0.81, T_CMB=PHYSICS.t_cmb,
                           Neff=PHYSICS.n_eff, transfer_function="eisenstein_hu")
    a = np.array([1.0, 0.5, 0.1, 0.01])
    ours, theirs = np.asarray(bp.growth_factor_unnorm(lcdm, a)), ccl.growth_factor_unnorm(lcdm_c, a)
    assert np.allclose(ours / ours[0], theirs / theirs[0], rtol=2e-5, atol=0)
    assert np.isclose(float(bp.growth_factor_unnorm(lcdm, 1e-3)), 1e-3, rtol=0.25)     # ~ a early on (radiation)


def test_kernels_against_ccl(setup):
    ccl, cosmo, cc, _ = setup
    s = (Z, 0.3 + 0.1 * Z)
    pairs = [(bp.get_lensing_kernel(cosmo, dndz=(Z, NZ)), ccl.get_lensing_kernel(cc, dndz=(Z, NZ))),
             (bp.get_lensing_kernel(cosmo, dndz=(Z, NZ), mag_bias=s),
              ccl.get_lensing_kernel(cc, dndz=(Z, NZ), mag_bias=s)),
             (bp.get_density_kernel(cosmo, dndz=(Z, NZ)), ccl.get_density_kernel(cc, dndz=(Z, NZ))),
             (bp.get_kappa_kernel(cosmo, z_source=1100.0, n_samples=100),
              ccl.get_kappa_kernel(cc, z_source=1100.0, n_samples=100))]
    for (chi, kernel), (chi_c, kernel_c) in pairs:
        on_ccl = np.interp(chi_c, np.asarray(chi), np.asarray(kernel))
        large = np.abs(kernel_c) > 1e-2 * np.abs(kernel_c).max()
        assert np.max(np.abs(on_ccl[large] / kernel_c[large] - 1)) < 2e-3


@pytest.mark.slow
def test_redshift_space_correlations_against_ccl(setup):
    # errors relative to the largest value: xi(r, mu = 1) crosses zero near 45 Mpc
    ccl, cosmo, _, calc = setup
    r = np.linspace(20, 150, 27)

    def close(mine, theirs, tolerance):
        return np.max(np.abs(np.asarray(mine) - theirs)) / np.max(np.abs(theirs)) < tolerance

    for mu in (0.0, 0.5, 1.0):
        assert close(bp.correlation_3dRsd(cosmo, r=r, a=1.0, mu=mu, beta=0.5),
                     ccl.correlation_3dRsd(calc, r=r, a=1.0, mu=mu, beta=0.5), 3e-3), mu
    assert close(bp.correlation_3dRsd_avgmu(cosmo, r=r, a=1.0, beta=0.5),
                 ccl.correlation_3dRsd_avgmu(calc, r=r, a=1.0, beta=0.5), 1e-3)
    sigma = np.linspace(20, 120, 6)
    assert close(bp.correlation_pi_sigma(cosmo, pi=30.0, sigma=sigma, a=1.0, beta=0.5),
                 ccl.correlation_pi_sigma(calc, pi=30.0, sigma=sigma, a=1.0, beta=0.5), 2e-3)


def test_neutrino_masses_against_ccl():
    ccl = pytest.importorskip("pyccl")
    for split in ("normal", "inverted", "equal", "single", "sum"):
        for total in (0.06 if split != "inverted" else 0.11, 0.1, 0.3):
            ours = np.atleast_1d(np.asarray(bp.nu_masses(m_nu=total, mass_split=split)))
            assert np.allclose(ours, np.atleast_1d(ccl.nu_masses(m_nu=total, mass_split=split)),
                               rtol=1e-8, atol=0), split
    assert np.allclose(bp.nu_masses(Omega_nu_h2=0.1 / 93.14, mass_split="normal"),
                       ccl.nu_masses(Omega_nu_h2=0.1 / 93.14, mass_split="normal"), rtol=1e-8, atol=0)
    assert bp.nu_masses(m_nu=0, mass_split="normal").size == 0
    with pytest.raises(ValueError, match="hierarchy"):
        bp.nu_masses(m_nu=0.05, mass_split="normal")
    # differentiable in the sum: the three masses add up to it, so their derivatives add up to one
    assert float(jax.jacfwd(lambda s: bp.nu_masses(m_nu=s, mass_split="normal"))(0.1).sum()) == pytest.approx(1.0)


def test_sigma2_b_from_mask_against_ccl():
    # a mask's angular power spectrum (a cap of 1000 deg^2, smoothed), given to both; CCL with boltzemu's P_lin
    ccl = pytest.importorskip("pyccl")
    cosmo = bp.Cosmology(omega_cdm=0.12, omega_b=0.0224, h=0.67, n_s=0.965, sigma8=0.81, transfer_function="emulator")
    a_tab, k = np.linspace(1 / 11, 1, 60), np.logspace(-4.5, 2.5, 800)
    cc = ccl.CosmologyCalculator(Omega_c=0.12 / 0.67**2, Omega_b=0.0224 / 0.67**2, h=0.67, n_s=0.965, sigma8=0.81,
                                 T_CMB=PHYSICS.t_cmb, Neff=PHYSICS.n_eff,
                                 pk_linear={"a": a_tab, "k": k,
                                                                                     "delta_matter:delta_matter":
                                                                     np.asarray(cosmo.linear_matter_power(k, a_tab))})
    ell = np.arange(1500)
    mask_wl = (2 * ell + 1) / (4 * np.pi) * np.exp(-((ell / 60.0) ** 2)) / 0.024
    a = np.array([1.0, 0.9, 0.6, 0.3])
    assert np.allclose(bp.sigma2_B_from_mask(cosmo, a, mask_wl=mask_wl), ccl.sigma2_B_from_mask(cc, a, mask_wl=mask_wl),
                       rtol=1e-4, atol=0)
