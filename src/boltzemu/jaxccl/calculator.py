r"""CCL's `CosmologyCalculator`: a cosmology whose matter power spectra are given as tables, in JAX.

CCL's calculator takes the linear and nonlinear $P(k, a)$ (and optionally the background and the growth) from the
user, as dictionaries of arrays, and computes everything else from them. boltzemu's takes the same arguments and
returns a `Cosmology` whose linear spectrum is the table (`transfer_function=` a tabulated spectrum, as an emulator of
$P(k, z)$ itself would be) and whose nonlinear spectrum is the second table, or halofit or HMcode-2020 applied to the
first (`nonlinear_model=`). Every function of boltzemu then runs on the tables, and stays differentiable in them and
in the parameters.

Departures from CCL: the background and the growth are always computed from the parameters (`background=` and
`growth=` are refused); and tables of other pairs than `"delta_matter:delta_matter"` are refused.
"""

import warnings

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from boltzemu.cosmology import Cosmology
from boltzemu.jaxccl.pk2d import Pk2D

PAIR = "delta_matter:delta_matter"


class TabulatedPower(eqx.Module):
    r"""A tabulated $P(k, a)$ used as `Cosmology`'s linear spectrum: called as `(k, a, cosmo)`, with `kind`
    `"linear_power"`, as an emulator of $P(k, z)$ itself.

    Attributes:
        table: The `Pk2D`, interpolated in $\ln P$; before its earliest scale factor it is scaled by the growth.
    """

    table: Pk2D
    kind: str = eqx.field(static=True, default="linear_power")

    def __call__(self, k, a, cosmo=None):
        return self.table(k, a, cosmo)


def _table(spectrum, name):
    """A Pk2D from CCL's dictionary {"a": (n_a,), "k": (n_k,), "delta_matter:delta_matter": (n_a, n_k)}."""
    missing = [key for key in ("a", "k", PAIR) if key not in spectrum]
    if missing:
        raise ValueError(f"{name} needs {missing}, as CCL's: {{'a': a, 'k': k, '{PAIR}': P(a, k)}}")
    others = [key for key in spectrum if key not in ("a", "k", PAIR)]
    if others:
        raise ValueError(f"{name}: boltzemu reads only {PAIR!r}, not {others}")
    a, k, p = (jnp.asarray(spectrum[key], dtype=float) for key in ("a", "k", PAIR))
    if not isinstance(a, jax.core.Tracer) and np.all(np.diff(np.asarray(a)) < 0):    # CCL accepts either order
        a, p = a[::-1], p[::-1]
    return Pk2D(a_arr=a, lk_arr=jnp.log(k), pk_arr=jnp.log(p), is_logp=True)


class _NoNonlinear(eqx.Module):
    """The nonlinear spectrum of a calculator given none: refused when asked for, as in CCL."""

    def __call__(self, k, a, cosmo=None):
        raise ValueError("this CosmologyCalculator has no nonlinear spectrum: pass pk_nonlin, or nonlinear_model "
                         '("halofit" or "hmcode2020"), as in CCL; or nonlinear=False where it is used')


def CosmologyCalculator(*, Omega_c=None, Omega_b=None, h=None, n_s=None, sigma8=None, A_s=None,  # noqa: N802, N803
                        Omega_k=0.0, Omega_g=None, Neff=None, m_nu=0.0, mass_split="normal", w0=-1.0,  # noqa: N803
                        wa=0.0, T_CMB=None, T_ncdm=None, mg_parametrization=None, background=None,  # noqa: N803
                        growth=None, pk_linear=None, pk_nonlin=None, nonlinear_model=None):
    r"""A cosmology on tabulated power spectra, with CCL's arguments.

    The cosmological parameters (`Omega_c`, `Omega_b`, `h`, `n_s`, `sigma8`, `A_s`, `Omega_k`, `Omega_g`, `Neff`,
    `m_nu`, `mass_split`, `w0`, `wa`, `T_CMB`, `T_ncdm`, `mg_parametrization`) are those of `Cosmology`, with CCL's
    names; the background and the growth follow from them. Neither `sigma8` nor `A_s` is needed: the tables carry the
    amplitude, and `cosmo["sigma8"]` is NaN unless given.

    Args:
        background: CCL's tabulated background: refused (boltzemu computes it from the parameters).
        growth: CCL's tabulated growth: refused, as `background`.
        pk_linear: The linear spectrum of all matter, CCL's dictionary `{"a": a, "k": k,
            "delta_matter:delta_matter": P}`, `a` (n_a,), `k` in $\mathrm{Mpc}^{-1}$ (n_k,), `P` in
            $\mathrm{Mpc}^3$ (n_a, n_k).
        pk_nonlin: The nonlinear spectrum, the same way.
        nonlinear_model: Without `pk_nonlin`, the nonlinear model applied to `pk_linear`: `"halofit"` or
            `"hmcode2020"` (boltzemu's name for HMcode-2020; CCL offers `"halofit"` only here); `None` for none.

    Returns:
        A `Cosmology`.
    """
    if background is not None or growth is not None:
        raise NotImplementedError("CosmologyCalculator: boltzemu computes the background and the growth from the "
                                  "parameters; pass the power spectra only (pk_linear, pk_nonlin)")
    if pk_linear is None:
        raise ValueError("CosmologyCalculator needs pk_linear: boltzemu computes no linear spectrum of its own here")
    if pk_nonlin is not None and nonlinear_model is not None:
        raise ValueError("give pk_nonlin or nonlinear_model, not both")
    if nonlinear_model not in (None, "halofit", "hmcode2020"):
        raise ValueError('nonlinear_model must be "halofit", "hmcode2020" or None')
    if nonlinear_model == "hmcode2020" and n_s is None:
        raise ValueError("HMcode-2020 needs n_s (its no-wiggle spectrum)")
    nonlinear = (_table(pk_nonlin, "pk_nonlin") if pk_nonlin is not None
                 else nonlinear_model if nonlinear_model is not None else _NoNonlinear())
    optional = {name: value for name, value in dict(Omega_g=Omega_g, Neff=Neff, T_CMB=T_CMB, T_ncdm=T_ncdm).items()
                if value is not None}
    amplitude = dict(A_s=A_s) if A_s is not None else dict(sigma8=jnp.nan if sigma8 is None else sigma8)
    with warnings.catch_warnings():
        # the tables sit in Cosmology's static backend fields; that works under jit and grad (tests/test_calculator.py)
        warnings.filterwarnings("ignore", message="A JAX array is being set as static")
        return Cosmology(Omega_c=Omega_c, Omega_b=Omega_b, h=h, n_s=jnp.nan if n_s is None else n_s, **amplitude,
                         Omega_k=Omega_k, m_nu=m_nu, mass_split=mass_split, w0=w0, wa=wa,
                         mg_parametrization=mg_parametrization, matter="total",
                         transfer_function=TabulatedPower(_table(pk_linear, "pk_linear")),
                         matter_power_spectrum=nonlinear, **optional)

