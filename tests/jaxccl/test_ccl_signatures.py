"""Every public function, class and method of pyccl (3.3) has its counterpart in boltzemu, with CCL's arguments; and
the pieces added for that agree with CCL."""

import inspect
import warnings

import jax
import numpy as np
import pytest

import boltzemu as bp
from boltzemu import jaxccl

ccl = pytest.importorskip("pyccl")
warnings.filterwarnings("ignore")

# CCL's internals and its Boltzmann codes, which have no counterpart: they are not part of CCL's interface for users
INTERNALS = {
    "CCLObject",
    "CCLAutoRepr",
    "CCLNamedClass",
    "UnlockInstance",
    "unlock_instance",
    "warn_api",
    "deprecated",
    "deprecate_attr",
    "lib",
    "CacheInfo",
    "CachedObject",
    "Caching",
    "cache",
    "hash_",
    "ObjectLock",
    "CustomEq",
    "CustomRepr",
    "resample_array",
    "DefaultParams",
    "CCLParameters",
    "SplineParams",
    "GSLParams",
    "PhysicalConstants",
    "FFTLogParams",
    "CosmologyParams",
    "CLevelErrors",
}

# CCL's objects change in place (update_parameters). boltzemu's profiles, halo ingredients, baryon models and PT
# tracers do too (compat.update_parameters); its tables, tracers and calculators do not (one builds another), and a
# cosmology cannot change, as in CCL
IMMUTABLE = {"update_parameters"}

# CCL names that boltzemu has as functions returning the object (the object has CCL's methods; tested below), abstract
# classes without methods, and arguments that CCL's caching decorators add to its methods' signatures. Cosmology lacks
# one method of CCL's, sigma8(): cosmo.sigma8 is the parameter (CCL's cosmo["sigma8"]), and bp.sigma8(cosmo) is CCL's
# ccl.sigma8(cosmo); test_factories_give_objects_with_ccl_methods checks the others
FACTORIES = (
    "BaccoemuBaryons",
    "Baryons",
    "BaryonsBaccoemu",
    "BaryonsSchneider15",
    "BaryonsvanDaalen19",
    "CosmicemuMTIIPk",
    "CosmicemuMTIVPk",
    "CosmologyCalculator",
    "EmulatorPk",
    "NzTracer",
)
CACHED = (
    "get_camb_pk_lin",
    "growth_factor",
    "growth_factor_unnorm",
    "growth_rate",
    "linear_matter_power",
    "nonlin_matter_power",
)
BY_DESIGN = (
    {("METHODS", name) for name in FACTORIES}
    | {("METHODS", f"baryons.{name}") for name in FACTORIES if "Baryons" in name}
    | {("METHODS", "Cosmology")}
    | {("MARGS", f"Cosmology.{name}") for name in CACHED}
    | {("ARGS", "halos.HMIngredients")}
)  # abstract: its subclasses take mass_def and mass_def_strict

MODULES = [
    ("", ccl, [bp, jaxccl]),
    ("halos.", ccl.halos, [bp.halos]),
    ("nl_pt.", ccl.nl_pt, [bp.nl_pt]),
    ("baryons.", ccl.baryons, [jaxccl.baryons, jaxccl]),
]


def _arguments(obj):
    try:
        target = obj.__init__ if inspect.isclass(obj) else obj
        parameters = inspect.signature(target).parameters.values()
    except (TypeError, ValueError):
        return None
    parameters = list(parameters)
    if any(p.kind == p.VAR_KEYWORD for p in parameters):
        return None  # takes any name (boltzemu's update_parameters, by field)
    return {p.name for p in parameters if p.name not in ("self", "args") and p.kind != p.VAR_POSITIONAL}


def _public_methods(cls):
    return {n for n, v in inspect.getmembers(cls) if not n.startswith("_") and callable(v)}


def gaps():
    """What CCL has that boltzemu lacks: (kind, name, detail) for missing names, arguments and methods."""
    found = []
    for prefix, theirs_module, mine_modules in MODULES:
        for name in sorted(dir(theirs_module)):
            theirs = getattr(theirs_module, name)
            if (
                name.startswith("_")
                or name in INTERNALS
                or inspect.ismodule(theirs)
                or not callable(theirs)
                or isinstance(theirs, type)
                and issubclass(theirs, BaseException)
            ):
                continue
            mine = next((getattr(m, name) for m in mine_modules if hasattr(m, name)), None)
            label = prefix + name
            if mine is None:
                found.append(("MISSING", label, ""))
                continue
            theirs_args, mine_args = _arguments(theirs), _arguments(mine)
            if theirs_args is not None and mine_args is not None and theirs_args - mine_args:
                found.append(("ARGS", label, sorted(theirs_args - mine_args)))
            if inspect.isclass(theirs):
                lacking = _public_methods(theirs) - (_public_methods(mine) if inspect.isclass(mine) else set())
                lacking -= INTERNALS | IMMUTABLE
                if lacking:
                    found.append(("METHODS", label, sorted(lacking)))
                for method in _public_methods(theirs) & (_public_methods(mine) if inspect.isclass(mine) else set()):
                    a, b = _arguments(getattr(theirs, method)), _arguments(getattr(mine, method))
                    if a is not None and b is not None and a - b:
                        found.append(("MARGS", f"{label}.{method}", sorted(a - b)))
    return [g for g in found if (g[0], g[1]) not in BY_DESIGN]


def test_every_ccl_name_and_argument_exists():
    assert gaps() == []


def test_factories_give_objects_with_ccl_methods():
    cosmo = bp.Cosmology(Omega_c=0.25, Omega_b=0.05, h=0.7, n_s=0.96, sigma8=0.8, transfer_function="eisenstein_hu")
    for model in (jaxccl.BaryonsSchneider15(), jaxccl.BaryonsvanDaalen19()):
        assert _public_methods(ccl.baryons.BaryonsSchneider15) - _public_methods(type(model)) == set()
    assert {"get_pk2d", "get_pk_at_a"} <= _public_methods(type(jaxccl.CosmicemuMTIVPk()))
    for name in _public_methods(ccl.Cosmology) - {"sigma8"}:
        assert callable(getattr(cosmo, name)), name
    assert isinstance(jaxccl.WeakLensingTracer(cosmo, dndz=(np.linspace(0, 1, 10), np.ones(10))), jaxccl.NzTracer)
    assert isinstance(jaxccl.CosmicemuMTIVPk(), jaxccl.EmulatorPk)
    assert jaxccl.Baryons.create_instance("Schneider15", eta_b=0.4).eta_b == 0.4
    assert jaxccl.CorrelationTypes.GG_PLUS == "GG+" and jaxccl.Species.MATTER == "matter"


EH = dict(Omega_c=0.25, Omega_b=0.05, h=0.7, n_s=0.96, sigma8=0.8, transfer_function="eisenstein_hu")


@pytest.fixture(scope="module")
def cosmologies():
    jax.config.update("jax_enable_x64", True)
    return bp.Cosmology(**EH), ccl.Cosmology(**EH)


def percent(x, y):
    return 100 * np.max(np.abs(np.asarray(x) / np.asarray(y) - 1))


def test_spline_grids_and_tables_as_ccl(cosmologies):
    mine, theirs = cosmologies
    assert np.allclose(jaxccl.get_pk_spline_a(), ccl.get_pk_spline_a(), rtol=1e-14, atol=0)
    assert np.allclose(np.exp(jaxccl.get_pk_spline_lk()), np.exp(ccl.get_pk_spline_lk()), rtol=1e-13, atol=0)

    def power_law(k, a):
        return 1e4 * a**2 * (k / 0.1) ** -1.5

    table, reference = (lib.Pk2D.from_function(power_law, is_logp=False) for lib in (jaxccl, ccl))
    k = np.geomspace(1e-3, 10, 30)
    assert percent(table(k, 0.6), reference(k, 0.6)) < 1e-6
    # the cosmology's spectra as tables on CCL's grid (CCL's Eisenstein & Hu departs from the paper's by 0.04%, which
    # boltzemu follows); at z > 10 halofit departs (it finds no nonlinear scale there), hence a >= 0.1
    for a in (1.0, 0.5, 0.1):
        assert percent(mine.get_linear_power()(k, a), theirs.get_linear_power()(k, a)) < 0.05
        assert percent(mine.get_nonlin_power()(k, a), theirs.get_nonlin_power()(k, a)) < 0.05
    with pytest.raises(KeyError):
        mine.get_linear_power("delta_cdm:delta_cdm")
    assert mine.compute_growth() is None


def test_halo_model_integrals_as_ccl(cosmologies):
    mine, theirs = cosmologies
    k, a = np.geomspace(0.01, 5, 7), 0.8

    def calculator(lib):
        concentration = lib.halos.ConcentrationDuffy08(mass_def="200m")
        hmc = lib.halos.HMCalculator(
            mass_function=lib.halos.MassFuncTinker08(mass_def="200m"),
            halo_bias=lib.halos.HaloBiasTinker10(mass_def="200m"),
        )
        return hmc, lib.halos.HaloProfileNFW(mass_def="200m", concentration=concentration)

    (hmc, profile), (hmc_ccl, profile_ccl) = calculator(bp), calculator(ccl)
    two, two_ccl = bp.halos.Profile2pt(), ccl.halos.Profile2pt()
    i13 = hmc.I_1_3(mine, k, a, profile, prof_2pt=two)
    assert i13.shape == (7, 7)
    assert percent(i13, hmc_ccl.I_1_3(theirs, k, a, profile_ccl, prof_2pt=two_ccl)) < 0.01
    assert (
        percent(
            hmc.I_1_2(mine, k, a, profile, prof_2pt=two, diag=False),
            hmc_ccl.I_1_2(theirs, k, a, profile_ccl, prof_2pt=two_ccl, diag=False),
        )
        < 0.01
    )
    assert hmc.mass_def.name == "200m"  # from the ingredients, as CCL
    with pytest.raises(ValueError, match="Inconsistent mass definitions"):
        bp.halos.HMCalculator(
            mass_function=bp.halos.MassFuncTinker08(mass_def="200m"),
            halo_bias=bp.halos.HaloBiasTinker10(mass_def="500c"),
        )


def test_kernel_averaged_scale_factor_as_ccl(cosmologies):
    mine, theirs = cosmologies
    z = np.linspace(0, 2, 200)
    nz, b = np.exp(-(((z - 0.8) / 0.2) ** 2)), 1 + z
    for build in (
        lambda lib, c: lib.WeakLensingTracer(c, dndz=(z, nz), ia_bias=(z, 0.5 * np.ones_like(z))),
        lambda lib, c: lib.NumberCountsTracer(c, dndz=(z, nz), bias=(z, b), mag_bias=(z, 0.3 + 0 * z), has_rsd=True),
        lambda lib, c: lib.CMBLensingTracer(c, z_source=1100.0),
        lambda lib, c: lib.ISWTracer(c),
    ):
        assert percent(build(bp, mine).get_avg_weighted_a(mine), build(ccl, theirs).get_avg_weighted_a()) < 0.05


def test_lagrangian_templates_as_ccl(cosmologies):
    # the input linear spectra differ by CCL's Eisenstein & Hu departure (0.04%); the twelve LPT spectra themselves
    # agree with velocileptors to 1e-8 (test_lpt)
    mine, theirs = cosmologies
    calculator, reference = bp.nl_pt.LagrangianPTCalculator(cosmo=mine), ccl.nl_pt.LagrangianPTCalculator(cosmo=theirs)
    k = np.geomspace(0.02, 0.5, 15)
    for kind in ("m:m", "m:b1", "b1:b2", "b2:b2", "bs:bk2", "bk2:bk2", "b3nl:b1"):
        values, expected = calculator.get_pk2d_template(kind)(k, 0.8), reference.get_pk2d_template(kind)(k, 0.8)
        assert np.abs(np.asarray(values) - expected).max() < 5e-3 * np.abs(expected).max(), kind
    assert calculator.get_pk2d_template("b3nl:b2") is None
    tracer = bp.nl_pt.PTNumberCountsTracer(b1=2.0)
    assert tracer.get_bias("b1", 0.5) == 2.0 and tracer.b1(0.5) == 2.0
    assert tracer.get_bias("bs", 0.5) == 0.0  # not given: zero, as CCL
    with pytest.raises(KeyError):
        tracer.get_bias("c1", 0.5)


def test_ccl_arguments_are_accepted(cosmologies):
    mine, _ = cosmologies
    z = np.linspace(0, 2, 100)
    tracer = bp.WeakLensingTracer(mine, dndz=(z, np.exp(-(((z - 0.8) / 0.2) ** 2))), n_samples=100)
    ell = np.array([100.0, 300.0])
    cl, meta = bp.angular_cl(mine, tracer, tracer, ell, limber_integration_method="spline", return_meta=True)
    assert np.allclose(cl, bp.angular_cl(mine, tracer, tracer, ell), rtol=1e-12, atol=0) and meta == {"l_limber": -1}
    with pytest.raises(NotImplementedError):
        bp.angular_cl(mine, tracer, tracer, ell, non_limber_integration_method="MATTER")
