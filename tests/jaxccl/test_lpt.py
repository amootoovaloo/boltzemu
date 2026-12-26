"""Lagrangian perturbation theory (jaxccl.lpt): velocileptors' resummed, k-expanded CLEFT in JAX, against
velocileptors itself and CCL's LagrangianPTCalculator; derivatives."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import boltzemu as bp
from boltzemu.jaxccl import lpt

velocileptors = pytest.importorskip("velocileptors")
PARAMS = dict(omega_cdm=0.12, omega_b=0.0224, h=0.67, n_s=0.965, sigma8=0.81)
TABLE_RTOL = 1e-6        # the same steps (measured: 3e-8 of each spectrum's scale, with BAO)
CCL_RTOL = 1e-5          # with CCL, the two codes' linear spectra (BBKS: 1e-6) and growth (measured: 2e-6)


@pytest.fixture(scope="module")
def spectrum():
    cosmo = bp.Cosmology(**PARAMS, m_nu=0.1)
    h = float(cosmo.h)
    k = np.logspace(-4, 2, 120)
    return k / h, np.asarray(cosmo.linear_matter_power(k, 1.0)) * h**3


def test_no_wiggle_and_table_against_velocileptors(spectrum):
    from velocileptors.EPT.cleft_kexpanded_resummed_fftw import RKECLEFT  # noqa: PLC0415 (after importorskip)
    from velocileptors.Utils.pnw_dst import pnw_dst  # noqa: PLC0415

    k, p = spectrum
    _, reference = pnw_dst(k, p)
    assert np.allclose(lpt.no_wiggle(jnp.asarray(k), jnp.asarray(p)), reference, rtol=1e-6, atol=0)
    growth = np.array([0.6, 1.0])
    cleft = RKECLEFT(k, p)
    tables = []
    for d in growth:
        cleft.make_ptable(D=d, kmin=k[0], kmax=k[-1], nk=len(k))
        tables.append(cleft.pktable[:, 1:])
    reference = np.array(tables)
    mine = np.asarray(lpt.lpt_table(jnp.asarray(k), jnp.asarray(p), jnp.asarray(growth)))
    used = (k > 1e-3) & (k < 1.5)
    for i in range(lpt.N_COLUMNS):
        scale = np.abs(reference[:, used, i]).max()
        assert np.abs(mine[:, used, i] - reference[:, used, i]).max() < TABLE_RTOL * scale, i


@pytest.mark.parametrize("kinds", [("pt", "pt"), ("nonlinear", "nonlinear"), ("linear", "pt")])
def test_biased_spectra_against_ccl(kinds):
    ccl = pytest.importorskip("pyccl")
    mine = bp.Cosmology(**PARAMS, transfer_function="bbks")
    theirs = bp.to_ccl(mine)
    a = np.linspace(0.5, 1.0, 6)                    # CCL's 2D splines need several scale factors
    options = dict(a_arr=a, b1_pk_kind=kinds[0], bk2_pk_kind=kinds[1])
    calculator = bp.nl_pt.LagrangianPTCalculator(cosmo=mine, **options)
    reference = ccl.nl_pt.LagrangianPTCalculator(cosmo=theirs, **options)
    biases = dict(b1=1.7, b2=0.4, bs=-0.3, b3nl=0.2, bk2=0.5)
    galaxies, matter = bp.nl_pt.PTNumberCountsTracer(**biases), bp.nl_pt.PTMatterTracer()
    other = bp.nl_pt.PTNumberCountsTracer(b1=1.2, b2=-0.1, bs=0.1, b3nl=-0.2, bk2=0.3)
    ccl_tracers = {id(t): ccl.nl_pt.PTNumberCountsTracer(**t.biases) if t.type == "NC" else ccl.nl_pt.PTMatterTracer()
                   for t in (galaxies, matter, other)}
    k = np.geomspace(2e-3, 0.8, 60)
    for one, two in ((galaxies, galaxies), (galaxies, other), (galaxies, matter), (matter, matter)):
        p_mine = calculator.get_biased_pk2d(one, tracer2=two)
        p_ccl = reference.get_biased_pk2d(ccl_tracers[id(one)], tracer2=ccl_tracers[id(two)])
        for x in a[[0, -1]]:
            values, expected = np.asarray(p_mine(k, x)), p_ccl(k, x, theirs)
            assert np.abs(values - expected).max() < CCL_RTOL * np.abs(expected).max(), (one.type, two.type, x)


def test_lpt_derivatives():
    # exact at fixed edges of the BAO bump in the sine transform (integers): between omega_cdm = 0.12 and 0.1201 the
    # left edge moves by one, a step in velocileptors' spectra, so the finite differences stay on one side of it
    k = np.geomspace(0.01, 0.5, 6)

    def ln_power(theta):
        cosmo = bp.Cosmology(**{**PARAMS, "omega_cdm": theta[0], "sigma8": theta[1]})
        calculator = bp.nl_pt.LagrangianPTCalculator(cosmo=cosmo, a_arr=np.array([1.0]), b1_pk_kind="pt",
                                                     bk2_pk_kind="pt")
        galaxies = bp.nl_pt.PTNumberCountsTracer(b1=1.7, b2=0.4, bs=-0.3)
        return jnp.log(calculator.get_biased_pk2d(galaxies)(k, 1.0))

    point = jnp.array([0.12, 0.81])
    exact = np.asarray(jax.jit(jax.jacfwd(ln_power))(point))
    for i, (low, high) in enumerate(((-2e-5, 0.0), (-1e-4, 1e-4))):
        finite = np.asarray(ln_power(point.at[i].add(high)) - ln_power(point.at[i].add(low))) / (high - low)
        assert np.allclose(exact[:, i], finite, rtol=0, atol=1e-3 * np.abs(finite).max()), i


def test_lpt_refuses_alignments():
    calculator = bp.nl_pt.LagrangianPTCalculator(cosmo=bp.Cosmology(**PARAMS), a_arr=np.array([1.0]))
    with pytest.raises(ValueError, match="Intrinsic alignments"):
        calculator.get_biased_pk2d(bp.nl_pt.PTIntrinsicAlignmentTracer(c1=1.0))
