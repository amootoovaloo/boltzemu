"""Baccoemu (linear, nonlinear, baryons) in JAX, against CCL's on the same weights; derivatives. Never downloads:
skipped unless the weights are already on disk (the installed baccoemu's, or boltzemu's cache)."""

import importlib.util
import urllib.request
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import boltzemu as bp
from boltzemu.jaxccl import baccoemu

ccl = pytest.importorskip("pyccl")
spec = importlib.util.find_spec("baccoemu")
if spec is None or not all((Path(spec.origin).parent / v / f"{v}.h5").exists() for v in baccoemu.VERSIONS.values()):
    pytest.skip("baccoemu's weights are not on disk", allow_module_level=True)

PARAMS = dict(Omega_c=0.27, Omega_b=0.05, h=0.67, n_s=0.96, m_nu=0.1, w0=-0.95, wa=0.1)
K = np.geomspace(1e-3, 3, 100)
RTOL = 5e-4  # the same networks; CCL splines them in the scale factor (measured: 2e-4)


@pytest.fixture(autouse=True)
def no_downloads(monkeypatch):
    def refuse(*args, **kwargs):
        raise RuntimeError("a test tried to download")

    monkeypatch.setattr(urllib.request, "urlretrieve", refuse)


@pytest.mark.parametrize("amplitude", [dict(sigma8=0.81), dict(A_s=2.1e-9)])
def test_baccoemu_as_ccl(amplitude):
    mine = bp.Cosmology(
        **PARAMS, **amplitude, transfer_function=bp.BaccoemuLinear(), matter_power_spectrum=bp.BaccoemuNonlinear()
    )
    theirs = ccl.Cosmology(
        **PARAMS,
        **amplitude,
        T_ncdm=float(mine.T_ncdm),
        transfer_function=ccl.BaccoemuLinear(),
        matter_power_spectrum=ccl.BaccoemuNonlinear(),
    )
    for a in (1.0, 0.7, 0.5):
        assert np.allclose(mine.linear_matter_power(K, a), ccl.linear_matter_power(theirs, K, a), rtol=RTOL, atol=0)
        assert np.allclose(mine.nonlin_matter_power(K, a), ccl.nonlin_matter_power(theirs, K, a), rtol=RTOL, atol=0)
    for a in (1.0, 0.6):
        assert np.allclose(
            bp.BaccoemuBaryons(log10_M_c=13.8).boost_factor(mine, K, a),
            ccl.BaccoemuBaryons(log10_M_c=13.8).boost_factor(theirs, K, a),
            rtol=1e-7,
            atol=0,
        )


def test_baccoemu_refuses_and_differentiates():
    with pytest.raises(ValueError, match="outside the emulator's range"):
        bp.Cosmology(
            **{**PARAMS, "h": 0.95}, sigma8=0.81, matter_power_spectrum=bp.BaccoemuNonlinear()
        ).nonlin_matter_power(1.0, 1.0)

    def ln_power(theta):
        cosmo = bp.Cosmology(
            **{**PARAMS, "w0": theta[1]},
            sigma8=theta[0],
            transfer_function=bp.BaccoemuLinear(),
            matter_power_spectrum=bp.BaccoemuNonlinear(),
        )
        return jnp.log(cosmo.nonlin_matter_power(np.geomspace(0.05, 2, 5), 0.8))

    point = jnp.array([0.81, -0.95])
    exact = np.asarray(jax.jit(jax.jacfwd(ln_power))(point))
    for i in range(2):
        shift = jnp.zeros(2).at[i].set(1e-3)
        finite = np.asarray(ln_power(point + shift) - ln_power(point - shift)) / 2e-3
        # baccoemu's networks are ReLU, piecewise linear in their inputs: the exact derivative is that of the local
        # piece, a finite difference averages across kinks (measured: 0.8% of the largest in w0)
        assert np.allclose(exact[:, i], finite, rtol=0, atol=2e-2 * np.abs(finite).max())


BIAS = dict(b1=1.7, b2=0.4, bs=-0.3, bk2=0.5)
BIAS_PARAMS = dict(
    omega_cold=0.32, omega_baryon=0.05, ns=0.96, hubble=0.67, neutrino_mass=0.1, w0=-0.95, wa=0.1, sigma8_cold=0.79
)


def test_lbias_spectra_against_baccoemu():
    # the fifteen spectra of the bias expansion on the network's wavenumbers; where one changes sign, relative errors
    # mean nothing, so the measure is the largest value (measured: 1.4e-6)
    package = pytest.importorskip("baccoemu")
    if not all((Path(spec.origin).parent / v).exists() for v in baccoemu.BIAS_VERSIONS.values()):
        pytest.skip("baccoemu's bias weights are not on disk")
    expansion = package.Lbias_expansion(verbose=False)
    for a in (1.0, 0.7):
        _, reference = expansion.get_nonlinear_pnn(expfactor=a, **BIAS_PARAMS)
        mine = np.asarray(baccoemu.nonlinear_pnn(BIAS_PARAMS, a))
        for n in range(baccoemu.N_TERMS):
            assert np.abs(mine[n] - reference[n]).max() < 1e-5 * np.abs(reference[n]).max(), n


def test_lbias_calculator_as_ccl():
    # at the calculator's wavenumbers (between them, the two codes' splines of the table differ: 4e-4 of the largest)
    if not all((Path(spec.origin).parent / v).exists() for v in baccoemu.BIAS_VERSIONS.values()):
        pytest.skip("baccoemu's bias weights are not on disk")
    params = {**PARAMS, "sigma8": 0.81}
    mine = bp.Cosmology(**params)
    theirs = ccl.Cosmology(**params, T_ncdm=float(mine.T_ncdm), transfer_function="eisenstein_hu")
    a = np.linspace(0.5, 1.0, 6)
    calculator = bp.nl_pt.BaccoLbiasCalculator(cosmo=mine, a_arr=a)
    reference = ccl.nl_pt.BaccoLbiasCalculator(cosmo=theirs, a_arr=a)
    galaxies, matter = bp.nl_pt.PTNumberCountsTracer(**BIAS), bp.nl_pt.PTMatterTracer()
    galaxies_ccl, matter_ccl = ccl.nl_pt.PTNumberCountsTracer(**BIAS), ccl.nl_pt.PTMatterTracer()
    k = calculator.k_s[calculator.k_s > 1e-3]
    for pair, pair_ccl in (
        ((galaxies, None), (galaxies_ccl, None)),
        ((galaxies, matter), (galaxies_ccl, matter_ccl)),
        ((matter, None), (matter_ccl, None)),
    ):
        for x in (0.5, 1.0):
            values = np.asarray(calculator.get_biased_pk2d(pair[0], tracer2=pair[1])(k, x))
            expected = reference.get_biased_pk2d(pair_ccl[0], tracer2=pair_ccl[1])(k, x, theirs)
            assert np.abs(values - expected).max() < 5e-5 * np.abs(expected).max()
    with pytest.raises(ValueError, match="Intrinsic alignments"):
        calculator.get_biased_pk2d(bp.nl_pt.PTIntrinsicAlignmentTracer(c1=1.0))


def test_lbias_derivatives():
    if not all((Path(spec.origin).parent / v).exists() for v in baccoemu.BIAS_VERSIONS.values()):
        pytest.skip("baccoemu's bias weights are not on disk")
    k = np.geomspace(0.02, 0.3, 5)

    def ln_power(theta):
        cosmo = bp.Cosmology(**{**PARAMS, "sigma8": theta[0]})
        calculator = bp.nl_pt.BaccoLbiasCalculator(cosmo=cosmo, a_arr=np.array([1.0]))
        galaxies = bp.nl_pt.PTNumberCountsTracer(**{**BIAS, "b2": theta[1]})
        return jnp.log(calculator.get_biased_pk2d(galaxies)(k, 1.0))

    point = jnp.array([0.81, 0.4])
    exact = np.asarray(jax.jit(jax.jacfwd(ln_power))(point))
    for i in range(2):
        shift = jnp.zeros(2).at[i].set(1e-3)
        finite = np.asarray(ln_power(point + shift) - ln_power(point - shift)) / 2e-3
        assert np.allclose(exact[:, i], finite, rtol=0, atol=2e-2 * np.abs(finite).max())  # ReLU networks


def test_emulator_methods_as_ccl():
    # CCL's EmulatorPk methods: the networks' wavenumbers and spectra, and CCL's table of n_sampling_a scale factors
    mine = bp.Cosmology(**PARAMS, sigma8=0.81)
    theirs = ccl.Cosmology(**PARAMS, sigma8=0.81, T_ncdm=float(mine.T_ncdm), transfer_function="eisenstein_hu")
    for name in ("BaccoemuLinear", "BaccoemuNonlinear"):
        emulator, reference = getattr(bp, name)(), getattr(ccl, name)()
        for a in (1.0, 0.63):
            (k, p), (k_ccl, p_ccl) = emulator.get_pk_at_a(mine, a), reference.get_pk_at_a(theirs, a)
            assert np.allclose(k, k_ccl, rtol=1e-12, atol=0)
            assert np.allclose(p, p_ccl, rtol=RTOL, atol=0)
        k = K[(K > 1e-2) & (K < 1.0)]
        assert np.allclose(
            emulator.get_pk2d(mine)(k, 0.7), reference.get_pk2d(theirs)(k, 0.7, theirs), rtol=RTOL, atol=0
        )
    with pytest.raises(NotImplementedError):
        bp.BaccoemuNonlinear(nonlinear_emu_path="elsewhere")


def test_lbias_templates_as_ccl():
    # CCL's templates, at the calculator's wavenumbers and scale factors (CCL's spline grid from a = 0.4, as CCL's),
    # above 0.01 h/Mpc: below it the networks extrapolate, and the two codes differ (0.13% of the largest at 1e-3/Mpc;
    # the galaxy spectra take the linear spectrum there)
    if not all((Path(spec.origin).parent / v).exists() for v in baccoemu.BIAS_VERSIONS.values()):
        pytest.skip("baccoemu's bias weights are not on disk")
    params = {**PARAMS, "sigma8": 0.81}
    mine = bp.Cosmology(**params)
    theirs = ccl.Cosmology(**params, T_ncdm=float(mine.T_ncdm), transfer_function="eisenstein_hu")
    calculator = bp.nl_pt.BaccoLbiasCalculator(cosmo=mine)
    reference = ccl.nl_pt.BaccoLbiasCalculator(cosmo=theirs)
    assert np.allclose(calculator.a_s, reference.a_s, rtol=1e-14, atol=0)
    k, a = calculator.k_s[calculator.k_s > 0.01 * params["h"]], float(calculator.a_s[3])
    for kind in (
        "m:m",
        "m:b1",
        "m:b2",
        "m:bs",
        "m:bk2",
        "b1:b1",
        "b1:b2",
        "b1:bs",
        "b1:bk2",
        "b2:b2",
        "b2:bs",
        "b2:bk2",
        "bs:bs",
        "bs:bk2",
        "bk2:bk2",
    ):
        values, expected = calculator.get_pk2d_template(kind)(k, a), reference.get_pk2d_template(kind)(k, a, theirs)
        assert np.abs(np.asarray(values) - expected).max() < 5e-5 * np.abs(expected).max(), kind
    assert calculator.get_pk2d_template("b3nl:b1") is None


def test_the_download_checks_certificates_with_the_intermediate():
    # bacco.dipc.org sends no intermediate certificate: the shipped one completes the chain to certifi's root
    import ssl  # noqa: PLC0415

    import certifi  # noqa: PLC0415

    context = ssl.create_default_context(cafile=certifi.where())
    context.load_verify_locations(cafile=baccoemu.INTERMEDIATE)
    assert context.verify_mode == ssl.CERT_REQUIRED and context.check_hostname
    subjects = [dict(x[0] for x in c["subject"]).get("commonName") for c in context.get_ca_certs()]
    assert "Sectigo Public Server Authentication CA DV R36" in subjects
