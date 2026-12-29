"""The likelihood as a whole: the direct spectrum, its derivatives, and the published chain of KiDS-1000."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import boltzemu as bp
from kids1000.fisher import fisher_matrix


def test_tabulated_ratio_against_the_full_spectrum(likelihood, best_fit):
    """Interpolating the nonlinear ratio leaves ln L as it is with HMcode at every wavenumber."""
    direct = eqx.filter_jit(
        lambda p: likelihood.log_likelihood(p, power=lambda k, a, cosmo: cosmo.nonlin_matter_power(k, a))
    )
    assert float(likelihood.log_likelihood(best_fit)) == pytest.approx(float(direct(best_fit)), abs=2e-3)


def test_gradient_against_finite_differences(likelihood, best_fit):
    """The derivatives of ln L are its slopes."""
    best_fit = jax.tree.map(jnp.asarray, best_fit)
    value = eqx.filter_jit(likelihood.log_likelihood)
    gradient = eqx.filter_jit(jax.grad(likelihood.log_likelihood))(best_fit)
    for name, step in {"omega_cdm": 1e-4, "S8": 1e-4, "log10_T_AGN": 1e-3, "A_IA": 1e-3}.items():
        centre = getattr(best_fit, name)
        up, down = (value(best_fit._replace(**{name: centre + sign * step})) for sign in (1, -1))
        assert float(getattr(gradient, name)) == pytest.approx(float((up - down) / (2 * step)), rel=1e-3), name


def test_fisher_matrix_against_finite_differences(likelihood, best_fit):
    """At data equal to the prediction, chi^2 grows as the Fisher matrix says."""
    values = {name: float(value) for name, value in best_fit._asdict().items() if name != "u"}
    values |= {f"u_{i + 1}": float(value) for i, value in enumerate(best_fit.u)}
    fisher = fisher_matrix(likelihood, values, ["S8", "A_IA", "u_3"])
    theory = eqx.filter_jit(likelihood.theory)
    best_fit = jax.tree.map(jnp.asarray, best_fit)
    exact = eqx.tree_at(lambda x: x.values, likelihood, theory(best_fit))
    shifted = {
        "S8": (1e-3, best_fit._replace(S8=best_fit.S8 + 1e-3)),
        "A_IA": (1e-2, best_fit._replace(A_IA=best_fit.A_IA + 1e-2)),
        "u_3": (1e-2, best_fit._replace(u=best_fit.u.at[2].add(1e-2))),
    }
    for i, (step, parameters) in enumerate(shifted.values()):
        assert float(exact.chi2_of(theory(parameters))) == pytest.approx(fisher[i, i] * step**2, rel=2e-2)


def _camb_mead2016(row):
    """CAMB's nonlinear spectrum with HMcode-2016, that of the published chain, at one of its rows."""
    camb = pytest.importorskip("camb")
    omega_cdm, omega_b, h, n_s, _, feedback = row[:6]
    settings = camb.set_params(
        omch2=omega_cdm, ombh2=omega_b, H0=100 * h, ns=n_s, As=row[14], mnu=0.06, neutrino_hierarchy="normal"
    )
    settings.set_matter_power(redshifts=np.linspace(0, 5.95, 60)[::-1], kmax=40)
    settings.NonLinearModel.set_params("mead2016", HMCode_A_baryon=feedback, HMCode_eta_baryon=0.98 - 0.12 * feedback)
    settings.NonLinear = camb.model.NonLinear_pk
    k_h, z, power = camb.get_results(settings).get_matter_power_spectrum(minkh=1e-4, maxkh=20, npoints=400)
    return bp.Pk2D(
        a_arr=(1 / (1 + np.array(z)))[::-1],
        lk_arr=np.log(k_h * h),
        pk_arr=np.log(power / h**3)[::-1],
        extrap_order_hik=1,
    )


@pytest.mark.slow
def test_published_log_likelihoods(likelihood, best_fit, chain_folder):
    """With the matter spectrum of the published analysis, its log-likelihoods, over the whole of its posterior."""
    chain = np.loadtxt(chain_folder / "output_multinest_C.txt")
    drawn = np.random.default_rng(1).choice(len(chain), 8, p=chain[:, -1] / chain[:, -1].sum(), replace=False)
    log_likelihood = eqx.filter_jit(likelihood.log_likelihood)
    for row in chain[drawn]:
        parameters = best_fit._replace(
            omega_cdm=row[0], omega_b=row[1], h=row[2], n_s=row[3], S8=row[12], A_IA=row[6], u=row[7:12]
        )
        value = log_likelihood(jax.tree.map(jnp.asarray, parameters), power=_camb_mead2016(row))
        assert float(value) == pytest.approx(row[-3], abs=0.1)
