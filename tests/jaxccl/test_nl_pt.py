"""One-loop perturbation theory: the terms against FAST-PT, the spectra of biased galaxies and TATT alignments
against CCL's EulerianPTCalculator (which runs FAST-PT), their angular spectra, options and derivatives. FAST-PT needs
80 points per decade to reach 0.1%: at CCL's default, 20, it is off by up to 5% where a term changes sign."""

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import boltzemu as bp
from boltzemu.constants import PHYSICS
from boltzemu.jaxccl import nl_pt

warnings.filterwarnings("ignore")
H = 0.67
Z = np.linspace(0, 3, 600)
ONES = np.ones_like(Z)
N_LENS = np.where(Z > 0.26, np.exp(-0.5 * ((Z - 0.5) / 0.06) ** 2), 0.0)
N_SOURCE = np.where(Z > 0.2, np.exp(-0.5 * ((Z - 1.0) / 0.2) ** 2), 0.0)
ELL = np.array([30.0, 300.0, 2000.0])


def cosmology(omega_cdm=0.12, sigma8=0.81):
    return bp.Cosmology(omega_cdm=omega_cdm, omega_b=0.0224, h=H, n_s=0.965, sigma8=sigma8,
                        transfer_function="emulator")


def pt_tracers(module, cosmo):
    z = np.linspace(0, 3, 50)
    c1, cdelta, c2 = module.translate_IA_norm(cosmo, z=z, a1=1.0, a1delta=0.8, a2=0.6)
    return dict(galaxies=module.PTNumberCountsTracer(b1=1.8, b2=0.6, bs=-0.4, b3nl=0.3, bk2=0.1),
                others=module.PTNumberCountsTracer(b1=(z, 1 + 0.5 * z), b2=0.2), matter=module.PTMatterTracer(),
                shapes=module.PTIntrinsicAlignmentTracer(c1=(z, c1), c2=(z, c2), cdelta=(z, cdelta)))


def projections(module, cosmo):
    """Tracers with unit bias: the biases are in the spectra."""
    return dict(galaxies=module.NumberCountsTracer(cosmo, has_rsd=False, dndz=(Z, N_LENS), bias=(Z, ONES)),
                matter=module.WeakLensingTracer(cosmo, dndz=(Z, N_SOURCE)),
                shapes=module.WeakLensingTracer(cosmo, dndz=(Z, N_SOURCE), has_shear=False, ia_bias=(Z, ONES),
                                                use_A_ia=False))


@pytest.fixture(scope="module")
def setup():
    ccl = pytest.importorskip("pyccl")
    pytest.importorskip("fastpt")
    cosmo = cosmology()
    a, k = np.linspace(1 / 11, 1, 60), np.logspace(-5, 3, 1600)
    spectra = {name: {"a": a, "k": k, "delta_matter:delta_matter": np.asarray(p(k, a))}
               for name, p in (("pk_linear", cosmo.linear_matter_power), ("pk_nonlin", cosmo.nonlin_matter_power))}
    cc = ccl.CosmologyCalculator(Omega_c=0.12 / H**2, Omega_b=0.0224 / H**2, h=H, n_s=0.965, sigma8=0.81,
                                 T_CMB=PHYSICS.t_cmb, Neff=PHYSICS.n_eff,
                                 **spectra)
    reference = ccl.nl_pt.EulerianPTCalculator(with_NC=True, with_IA=True, cosmo=cc, nk_per_decade=80,
                                               a_arr=np.linspace(0.25, 1, 12))
    return ccl, cosmo, cc, reference, nl_pt.EulerianPTCalculator(with_NC=True, with_IA=True, cosmo=cosmo)


def test_terms_against_fast_pt():
    fastpt = pytest.importorskip("fastpt")
    cosmo = cosmology()

    def linear(k):
        return cosmo.linear_matter_power(k, 1.0)

    # P to 1000 1/Mpc: FAST-PT's power law beyond its grid, if that ends at 100, costs 1.5% at k = 10
    grid, k = np.logspace(-5, 3, 960), np.logspace(-3, 1, 40)
    fpt = fastpt.FASTPT(grid, to_do=["one_loop_dd", "dd_bias", "IA"], low_extrap=-5.001, high_extrap=3.001, n_pad=960)
    options = dict(P=np.asarray(linear(grid)), C_window=0.75)
    bias = fpt.one_loop_dd_bias_b3nl(**options)
    theirs = dict(zip(("one_loop", "", "d1d2", "d2d2", "d1s2", "d2s2", "s2s2", "sig4", "sig3nl"), bias))
    theirs.update(zip(("a00e", "c00e", "a0e0e", "a0b0b"), fpt.IA_ta(**options)))
    theirs.update(zip(("ae2e2", "ab2b2"), fpt.IA_tt(**options)))
    theirs.update(zip(("a0e2", "b0e2", "d0ee2", "d0bb2"), fpt.IA_mix(**options)))
    ours = nl_pt.one_loop_terms(k, linear)
    assert np.isclose(ours["sig4"], theirs["sig4"], rtol=1e-3, atol=0)
    for name in set(theirs) - {"", "sig4"}:
        expected = np.interp(np.log(k), np.log(grid), theirs[name] * grid**1.5) / k**1.5
        size = np.array([np.abs(expected[(k > x / 2) & (k < 2 * x)]).max() for x in k])      # terms change sign
        assert np.max(np.abs(ours[name] - expected) / size) < 2e-3, name


def test_convergence():
    cosmo, k = cosmology(), np.logspace(-3, 1, 12)
    coarse, fine = (nl_pt.one_loop_terms(k, lambda q: cosmo.linear_matter_power(q, 1.0), **nodes)
                    for nodes in ({}, dict(n_mu=128, per_octave=44)))
    for name, value in fine.items():
        assert np.max(np.abs(coarse[name] - value)) < 1e-3 * np.max(np.abs(value)), name


@pytest.mark.parametrize("pair", [("galaxies", "galaxies"), ("galaxies", "others"), ("galaxies", "matter"),
                                  ("galaxies", "shapes"), ("matter", "shapes"), ("shapes", "shapes"),
                                  ("matter", "matter"), ("shapes", "shapes", "bb")])
@pytest.mark.slow
def test_spectra_against_ccl(setup, pair):
    ccl, cosmo, cc, reference, calculator = setup
    ours, theirs = pt_tracers(nl_pt, cosmo), pt_tracers(ccl.nl_pt, cc)
    options = dict(return_ia_bb=True) if len(pair) == 3 else {}
    p = calculator.get_biased_pk2d(ours[pair[0]], tracer2=ours[pair[1]], **options)
    expected = reference.get_biased_pk2d(theirs[pair[0]], tracer2=theirs[pair[1]], **options)
    k = np.logspace(-3, 0.7, 50)
    for a in (1.0, 0.5):
        assert np.allclose(p(cosmo, k, 1 / a - 1)[0], expected(k, a, cc), rtol=2e-3, atol=0)
    if len(pair) == 2 and "others" not in pair and pair != ("matter", "matter"):
        mine, ccls = projections(bp, cosmo), projections(ccl, cc)
        cl = bp.angular_cl(cosmo, mine[pair[0]], mine[pair[1]], ELL, p_of_k_a=p)
        cl_c = ccl.angular_cl(cc, ccls[pair[0]], ccls[pair[1]], ELL, p_of_k_a=expected)
        assert np.allclose(cl, cl_c, rtol=2e-3, atol=0)


def test_linear_alignments_against_ccl(setup):
    # NLA alignments on their own (with the lensing they are too small a part to test their amplitude)
    ccl, cosmo, cc, _, _ = setup
    ours, theirs = (m.WeakLensingTracer(c, dndz=(Z, N_SOURCE), has_shear=False, ia_bias=(Z, ONES))
                    for m, c in ((bp, cosmo), (ccl, cc)))
    assert np.allclose(bp.angular_cl(cosmo, ours, ours, ELL), ccl.angular_cl(cc, theirs, theirs, ELL), rtol=1e-3,
                       atol=0)


@pytest.mark.slow
def test_templates_and_options(setup):
    ccl, cosmo, cc, reference, calculator = setup
    k = np.logspace(-3, 0.5, 20)
    for kind in ("b1:b2", "bs:m", "b2:bs", "bk2:b1", "c1:cdelta", "c2:c2", "m:m"):
        assert np.allclose(calculator.get_pk2d_template(kind)(cosmo, k, 1.0)[0],
                           reference.get_pk2d_template(kind)(k, 0.5, cc), rtol=3e-3, atol=1e-3), kind
    assert calculator.get_pk2d_template("b2:c1") is None
    with pytest.raises(ValueError, match="not valid"):
        calculator.get_pk2d_template("b1:b7")
    empty = nl_pt.EulerianPTCalculator(with_NC=True)
    galaxies, shapes = nl_pt.PTNumberCountsTracer(b1=1.5, b2=0.5), nl_pt.PTIntrinsicAlignmentTracer(c1=1.0)
    with pytest.raises(ValueError, match="no cosmology"):
        empty.get_biased_pk2d(galaxies)
    filled = empty.update_ingredients(cosmo)
    again = calculator.get_biased_pk2d(galaxies)
    assert np.allclose(filled.get_biased_pk2d(galaxies).values, again.values, rtol=1e-12, atol=0)
    # a calculator can be passed through jit
    inside = jax.jit(lambda calculator: calculator.get_biased_pk2d(galaxies)(cosmo, k, 1.0))(filled)
    assert np.allclose(inside, again(cosmo, k, 1.0), rtol=1e-10, atol=0)
    with pytest.raises(ValueError, match="with_IA"):
        filled.get_biased_pk2d(shapes)
    with pytest.raises(ValueError, match="B modes"):
        calculator.get_biased_pk2d(galaxies, tracer2=shapes, return_ia_bb=True)
    with pytest.raises(ValueError, match="prescription"):
        nl_pt.EulerianPTCalculator(b1_pk_kind="halofit")
    # linear leading spectrum, one loop, white noise removed on large scales, cutoff
    options = dict(b1_pk_kind="pt", bk2_pk_kind="linear", sub_lowk=True, k_cutoff=3.0)
    mine = nl_pt.EulerianPTCalculator(with_NC=True, cosmo=cosmo, **options)
    theirs = ccl.nl_pt.EulerianPTCalculator(with_NC=True, cosmo=cc, nk_per_decade=80, a_arr=np.linspace(0.25, 1, 12),
                                            **options)
    ours, reference_tracers = pt_tracers(nl_pt, cosmo), pt_tracers(ccl.nl_pt, cc)
    assert np.allclose(mine.get_biased_pk2d(ours["galaxies"])(cosmo, k, 1.0)[0],
                       theirs.get_biased_pk2d(reference_tracers["galaxies"])(k, 0.5, cc), rtol=3e-3, atol=0)


@pytest.mark.slow
def test_derivatives():
    @jax.jit
    def cl(p):
        cosmo = cosmology(p[0], p[1])
        calculator = nl_pt.EulerianPTCalculator(with_NC=True, cosmo=cosmo)
        galaxies = nl_pt.PTNumberCountsTracer(b1=p[2], b2=p[3], bs=-0.4)
        unit = bp.NumberCounts(Z, N_LENS, ONES)
        return bp.angular_cl(cosmo, unit, unit, ELL, p_of_k_a=calculator.get_biased_pk2d(galaxies))

    p = jnp.array([0.12, 0.81, 1.8, 0.6])
    exact = np.asarray(jax.jit(jax.jacfwd(cl))(p))
    for i in range(4):
        step = jnp.zeros(4).at[i].set(1e-3 * p[i])
        assert np.allclose(exact[:, i], (cl(p + step) - cl(p - step)) / (2e-3 * p[i]), rtol=1e-4, atol=0)
