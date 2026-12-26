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
from boltzemu.neutrinos import mass_shares, masses_from_shares

warnings.filterwarnings("ignore")
BASE = dict(omega_cdm=0.12, omega_b=0.0224, h=0.67, n_s=0.965)
K = np.geomspace(1e-3, 10, 120)
LIST_RTOL = 1e-3       # a list of masses on the emulator against CLASS (measured: 0.016-0.05%)
GENERAL_RTOL = 1e-4    # the general correction against a dedicated one (measured: 0.0014%)
LIST_DERIVATIVE_ATOL = 1.5e-2  # d ln P / d m_i of a list against CLASS, of the largest (measured: 0.6-0.8%)
Z = np.array([0.0, 1.0, 3.0])


def cosmology(**extension):
    return bp.Cosmology(**BASE, A_s=2.1e-9, transfer_function="emulator", **extension)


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
    with pytest.raises(NotImplementedError, match="Neff"):
        bp.Cosmology(**BASE, sigma8=0.8, Neff=3.5, transfer_function="eisenstein_hu").linear_matter_power(K, 1.0)
    curved = cosmology(Omega_k=0.02)
    tracer = bp.NumberCounts(np.linspace(0, 1, 50), np.ones(50), np.ones(50))
    with pytest.raises(NotImplementedError, match="flat"):
        bp.angular_cl(curved, tracer, tracer, np.array([10.0]), l_limber=50)


def test_neutrino_masses():
    masses = bp.nu_masses(m_nu=0.12, mass_split="normal")
    assert np.isclose(jnp.sum(masses), 0.12, rtol=1e-12) and masses.shape == (3,)
    expansion = cosmology(m_nu=0.12, mass_split="normal").expansion
    assert np.allclose(expansion.masses, masses, rtol=1e-12, atol=0)
    assert cosmology(m_nu=0.1, mass_split="single").n_massive_nu == 1


def test_neutrino_masses_as_ccl_takes_them():
    """CCL's default split, "normal", and its list of masses: a list that is a named split becomes that split (on the
    emulator too); any other list keeps its masses, for the background, the growth and the emulator (the general
    correction, "masses")."""
    ccl = pytest.importorskip("pyccl")
    base = dict(omega_cdm=0.12, omega_b=0.0224, h=0.67, n_s=0.965, sigma8=0.8)
    c = bp.Cosmology(**base, m_nu=0.1)
    assert c.mass_split == "normal" and c.n_massive_nu == 3
    theirs = ccl.Cosmology(Omega_c=0.12 / 0.67**2, Omega_b=0.0224 / 0.67**2, h=0.67, n_s=0.965, sigma8=0.8, m_nu=0.1)
    assert np.allclose(np.sort(np.asarray(c.expansion.masses)), np.sort(theirs["m_nu"]), rtol=1e-8, atol=0)
    with pytest.raises(ValueError, match="smallest sum"):
        bp.Cosmology(**base, m_nu=0.03)                                 # as CCL refuses it
    assert bp.Cosmology(**base, m_nu=0.03, mass_split="equal").n_massive_nu == 3
    assert bp.Cosmology(**base).n_massive_nu == 0                        # no mass: no species, whatever the split
    named = {"single": [0.0, 0.0, 0.06], "equal": [0.04] * 3,
             "normal": list(np.asarray(bp.nu_masses(m_nu=0.1, mass_split="normal")))}
    for split, masses in named.items():
        listed = bp.Cosmology(**base, m_nu=masses)
        assert listed.mass_split == split and listed.masses is None and np.isclose(listed.m_nu, sum(masses))
    listed = bp.Cosmology(**base, m_nu=[0.02, 0.03, 0.05], transfer_function="emulator")
    assert listed.mass_split == "list" and listed.n_massive_nu == 3 and np.isclose(listed.m_nu, 0.1)
    copied = bp.Cosmology(**{**base, "sigma8": None}, A_s=2.1e-9, m_nu=[0.02, 0.03, 0.05]).with_matter("total")
    assert copied.mass_split == "list" and np.allclose(copied.masses, [0.02, 0.03, 0.05], rtol=1e-12, atol=0)
    # the background of the list, against CLASS and against CCL given the same list
    z = np.array([0.1, 1.0, 3.0, 1000.0])
    run = class_runs.for_cosmology(listed, A_s=2.1e-9)
    # the emulator through the general correction, against CLASS (all matter, normalised by A_s), for three and for
    # two masses; and the general correction where a dedicated one exists (masses moved by one part in 10^4)
    k = np.geomspace(1e-4, 5, 60)
    for masses in ([0.02, 0.03, 0.05], [0.05, 0.1]):
        emulated = bp.Cosmology(**{**base, "sigma8": None}, A_s=2.1e-9, m_nu=masses, transfer_function="emulator",
                                matter="total")
        reference = class_runs.linear_power(class_runs.for_cosmology(emulated, A_s=2.1e-9), k, 0.0)
        assert np.allclose(emulated.linear_matter_power(k, 1.0), reference, rtol=LIST_RTOL, atol=0)
    normal = np.asarray(bp.nu_masses(m_nu=0.1, mass_split="normal"))
    general = bp.Cosmology(**base, m_nu=list(normal * (1 + 1e-4 * np.arange(1, 4))), transfer_function="emulator")
    dedicated = bp.Cosmology(**base, m_nu=0.1, transfer_function="emulator")
    assert general.mass_split == "list"
    assert np.allclose(general.transfer(k), dedicated.transfer(k), rtol=GENERAL_RTOL, atol=0)
    ours = np.asarray(bp.comoving_radial_distance(listed, 1 / (1 + z)))
    assert np.allclose(ours, [run.angular_distance(zi) * (1 + zi) for zi in z], rtol=2e-5, atol=0)
    assert np.allclose(ours, ccl.comoving_radial_distance(bp.to_ccl(listed, transfer_function="eisenstein_hu"),
                                                          1 / (1 + z)), rtol=2e-5, atol=0)
    a = np.linspace(0.1, 1, 10)
    assert np.allclose(listed.growth_factor(a), ccl.growth_factor(bp.to_ccl(listed, transfer_function="eisenstein_hu"),
                                                                  a), rtol=2e-5, atol=0)
    traced = jax.jit(lambda m: bp.Cosmology(**base, m_nu=m).n_massive_nu * jnp.ones(()))(jnp.array([0.02, 0.03, 0.05]))
    assert float(traced) == 3


def test_mass_shares():
    """The two shares of the general correction: their limits, and the masses back from them."""
    assert np.allclose(mass_shares(jnp.full(3, 0.05)), (1.0, 0.0), rtol=0, atol=1e-12)        # three equal masses
    assert np.allclose(mass_shares(jnp.array([0.1])), (0.0, 0.0), rtol=0, atol=1e-12)         # one massive species
    assert np.allclose(mass_shares(jnp.array([0.05, 0.05])), (0.0, 1.0), rtol=0, atol=1e-12)  # two equal masses
    for masses in ([0.02, 0.03, 0.05], [0.001, 0.01, 0.3], [0.04, 0.1]):
        padded = np.sort(np.concatenate([np.zeros(3 - len(masses)), masses]))
        back = masses_from_shares(sum(masses), *mass_shares(jnp.array(masses)))
        assert np.allclose(back, padded, rtol=1e-12, atol=1e-15)


@pytest.mark.slow
def test_derivatives_in_the_masses_of_a_list():
    """jax.grad of P(k) with respect to each mass of a list (traced: always the general correction), against central
    finite differences of CLASS."""
    base = dict(omega_cdm=0.12, omega_b=0.0224, h=0.67, n_s=0.965, A_s=2.1e-9, matter="total")
    k = np.geomspace(1e-3, 1.0, 40)
    masses = np.array([0.02, 0.03, 0.05])

    def ln_power(m):
        return jnp.log(bp.Cosmology(**base, m_nu=m).linear_matter_power(k, 1.0))

    exact = np.asarray(jax.jacfwd(ln_power)(jnp.asarray(masses)))                      # (n_k, 3)
    step = 0.002
    for i in range(3):
        shifted = [masses + s * step * np.eye(3)[i] for s in (1, -1)]
        up, down = (class_runs.linear_power(class_runs.for_cosmology(bp.Cosmology(**base, m_nu=list(m)),
                                                                     A_s=2.1e-9), k, 0.0) for m in shifted)
        finite = np.log(up / down) / (2 * step)
        assert np.allclose(exact[:, i], finite, rtol=0, atol=LIST_DERIVATIVE_ATOL * np.abs(finite).max())
