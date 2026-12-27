r"""The Dark Emulator's mass function (Nishimichi et al. 2019), CCL's `MassFuncNishimichi19`, in JAX.

The Dark Emulator predicts $dn/dM$ of its N-body simulations for 200m masses, $10^{12}$ to $10^{16}\,h^{-1}
M_\odot$, from six parameters, $(\omega_b, \omega_c, \Omega_\mathrm{de}, \ln(10^{10} A_s), n_s, w)$, in three steps:

1. $\sigma(M)$ from a Gaussian process over $(\omega_b, \omega_c, \Omega_\mathrm{de}, n_s)$ (four principal
   components), scaled by $\sqrt{A_s}$ and, for $w \neq -1$, by the ratio of the wCDM and ΛCDM growth since
   $z = 1000$;
2. the two coefficients $A(z)$ and $a(z)$ of a Tinker-like multiplicity function,
   $f(\sigma) = A[(\sigma/b)^{-a} + 1]\, e^{-c/\sigma^2}$, $b = 2.57 (1 + z)^{-\alpha}$, $c = 1.19$, from a second
   Gaussian process over the six parameters, at 21 redshifts, splined in $z$;
3. $dn/dM = -\Omega_m \rho_\mathrm{crit}\, f(D\sigma)\, (d\ln\sigma / d\ln M)/M^2$, with $D(z)$ the wCDM growth
   factor (an integral, here by double-exponential quadrature), splined in $\ln M$.

CCL adds the rest, kept here: $\omega_\nu = 0.00064$ fixed in $\Omega_\mathrm{de}$ (as Nishimichi et al.), $A_s$
required, zero above $10^{16}\,h^{-1}M_\odot$, below $10^{12}$ either refused or (with `extrapolate=True`) a power
law of the slope between $10^{12}$ and $10^{12.1}$, and the conversion to $dn/d\log_{10} M$ in $\mathrm{Mpc}^{-3}$.

The Gaussian processes' means are kernel rows times weights that `george` solves once, at loading; the kernels are
written here in JAX (`george`'s: a `ConstantKernel` of `ndim` dimensions is worth `ndim` times its constant, and the
quadratic forms of the full metrics are measured from `george`'s own values). The data are the `dark_emulator`
package's, read from its installation.

A cosmology outside the emulator's box (`RANGE`) but inside its wider range (`LINEAR_RANGE`, which bounds neither
$A_s$ nor $w$) is treated as the Dark Emulator treats it, through `darkemu_x_hod` as CCL calls it: $\sigma(M)$, the
density and the growth are those of the cosmology itself, the Gaussian process of $\sigma(M)$ extrapolating, while the
coefficients $A(z)$ and $a(z)$ are those at the nearest point of the box (the parameters clipped to it). Beyond the
wider range the cosmology is refused, as by the Dark Emulator.
"""

import functools

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from boltzemu.jaxccl.halos.hmfunc import MassFunc
from boltzemu.jaxccl.halos.massdef import MassDef, _mass_def
from boltzemu.log import get

logger = get(__name__)

RANGE = (
    ("omega_b", 0.0211375, 0.0233625),
    ("omega_c", 0.10782, 0.13178),
    ("Omega_de", 0.54752, 0.82128),
    ("ln(10^10 A_s)", 2.4752, 3.7128),
    ("n_s", 0.916275, 1.012725),
    ("w", -1.2, -0.8),
)
OMEGA_NU = 0.00064  # fixed by Nishimichi et al., as in CCL
LINEAR_RANGE = (
    ("omega_b", 0.02025, 0.02425),
    ("omega_c", 0.0998, 0.1398),
    ("Omega_de", 0.4594, 0.9094),
    ("ln(10^10 A_s)", -np.inf, np.inf),
    ("n_s", 0.8645, 1.0645),
    ("w", -np.inf, np.inf),
)
RHO_CRIT = 2.77536627e11  # the Dark Emulator's, (Msun/h) / (Mpc/h)^3
LN10 = 2.30258509299  # CCL's value


class _Arrays:
    """Fixed data held as attributes, not pytree leaves."""

    def __init__(self, **values):
        self.__dict__.update(values)


def _quadratic_form(kernel, scale, ndim):
    """A with r^2 = d A d, measured from george's own values of scale exp(-r^2 / 2)."""
    origin = np.zeros((1, ndim))

    def r2(d):
        return -2 * np.log(kernel.get_value(origin, d[None, :])[0, 0] / scale)

    diag = np.array([r2(np.eye(ndim)[i] * 1e-3) / 1e-6 for i in range(ndim)])
    eps = 1 / np.sqrt(diag)
    a = np.diag(diag)
    for i in range(ndim):
        for j in range(i + 1, ndim):
            d = np.zeros(ndim)
            d[i], d[j] = eps[i], eps[j]
            a[i, j] = a[j, i] = (r2(d) - diag[i] * eps[i] ** 2 - diag[j] * eps[j] ** 2) / (2 * eps[i] * eps[j])
    return a


@functools.cache
def _load():
    """The two Gaussian processes, their weights and principal components, and the emulator's grids."""
    import importlib.util  # noqa: PLC0415

    if importlib.util.find_spec("dark_emulator") is None:
        raise ImportError("MassFuncNishimichi19 needs the Dark Emulator's data: pip install dark_emulator (as CCL's)")
    from dark_emulator.darkemu.hmf import hmf_gp  # noqa: PLC0415

    hmf = hmf_gp()
    sm = hmf.sM
    sigma_gps = []
    for i, gp in enumerate(sm.gps):
        k = gp.kernel
        names, values = k.get_parameter_names(), k.get_parameter_vector()
        metric = np.exp([v for n, v in zip(names, values) if "log_M_" in n])
        sigma_gps.append(
            _Arrays(
                matern=type(k.k1.k2).__name__ == "Matern52Kernel",
                scale=4 * np.exp(values[0]),
                offset=4 * np.exp(values[-1]),
                a=np.diag(1 / metric),
                alpha=np.asarray(gp.apply_inverse(sm.ydata[:800, i])),
            )
        )
    coefficient_gps = []
    for i, gp in enumerate(hmf.gps.gps):
        scale = 6 * np.exp(gp.kernel.get_parameter_vector()[0])
        coefficient_gps.append(
            _Arrays(
                scale=scale,
                a=_quadratic_form(gp.kernel, scale, 6),
                alpha=np.asarray(gp.apply_inverse(hmf.gps.yall[:, i])),
            )
        )
    bounds = np.array(hmf.gps.xbounds)
    return _Arrays(
        sigma_x=np.asarray(sm.cosmos[:800]),
        sigma_gps=tuple(sigma_gps),
        ystd=sm.ystd,
        yavg=sm.yavg,
        sigma_eig=sm.eigdata,
        sigma_mean=sm.ymean,
        as_fid=float(sm.As_fid),
        hmf_x=np.asarray(hmf.gps.xall),
        hmf_gps=tuple(coefficient_gps),
        hmf_means=hmf.gps.means,
        hmf_eig=hmf.eigdata,
        hmf_mean=hmf.ymean,
        bounds=bounds,
        masses=hmf.Mlist,
        minus_z=-np.asarray(hmf.redshift_list),
    )


def _double_exponential(f, n=241, edge=3.5):
    r"""$\int_0^1 f(t, 1 - t)\, dt$ by tanh-sinh quadrature (endpoint singularities allowed): f takes t and 1 - t."""
    u = np.linspace(-edge, edge, n)
    s = np.pi * np.sinh(u)
    t, one_minus = 1 / (1 + np.exp(-s)), 1 / (1 + np.exp(s))
    weights = t * one_minus * np.pi * np.cosh(u) * (u[1] - u[0])
    return jnp.sum(weights * f(jnp.asarray(t), jnp.asarray(one_minus)))


def linear_growth(omega_de, w, z):
    r"""The Dark Emulator's unnormalised wCDM growth, $a \int_0^1 t^{\beta - 1}(1 - t)^{\gamma - \beta - 1}
    (1 - tx)^{-\alpha} dt$, $x = -\Omega_\mathrm{de} a^{-3w}/\Omega_m$."""
    a = 1 / (1 + z)
    alpha, beta, gamma = -1 / (3 * w), (w - 1) / (2 * w), 1 - 5 / (6 * w)
    x = -omega_de / (1 - omega_de) * a ** (-3 * w)
    return a * _double_exponential(
        lambda t, rest: t ** (beta - 1) * rest ** (gamma - beta - 1) * (1 - t * x) ** (-alpha)
    )


def _not_a_knot(x, y, x_new):
    """scipy's InterpolatedUnivariateSpline (cubic, through every point) at x_new."""
    from boltzemu.jaxccl.lpt import _second_derivatives, _spline  # noqa: PLC0415

    return _spline(x, y, _second_derivatives(x, y, "not-a-knot"), x_new)


def ln_dndm(params, z):
    r"""$\ln(dn/dM)$ on the emulator's masses (`masses`, $h^{-1}M_\odot$), in $(h/\mathrm{Mpc})^3 / (h^{-1}M_\odot)$,
    for params $(\omega_b, \omega_c, \Omega_\mathrm{de}, \ln(10^{10}A_s), n_s, w)$."""
    e = _load()
    ob, oc, ode, ln_as, ns, w = (params[i] for i in range(6))
    x4 = jnp.stack([ob, oc, ode, ns])
    rec = []
    for gp in e.sigma_gps:
        d = x4[None, :] - e.sigma_x
        r2 = jnp.einsum("ni,ij,nj->n", d, gp.a, d)
        base = (1 + jnp.sqrt(5 * r2) + 5 * r2 / 3) * jnp.exp(-jnp.sqrt(5 * r2)) if gp.matern else jnp.exp(-0.5 * r2)
        rec.append(jnp.sum((gp.scale * base + gp.offset) * gp.alpha))
    sigma = jnp.sqrt(
        jnp.exp(ln_as) / e.as_fid * jnp.exp((jnp.stack(rec) * e.ystd + e.yavg) @ e.sigma_eig + e.sigma_mean)
    )
    growth_w = linear_growth(ode, w, 0.0) / linear_growth(ode, w, 1000.0)
    growth_l = linear_growth(ode, -1.0, 0.0) / linear_growth(ode, -1.0, 1000.0)
    sigma = sigma * growth_w / growth_l  # one for w = -1
    sigma = sigma[200:]  # 10^12 to 10^16 Msun/h
    lnm = np.log(e.masses)
    om = 1 - ode
    f_to_num = -(om * RHO_CRIT) * jnp.gradient(jnp.log(sigma)) / np.gradient(lnm) / e.masses**2
    inside = jnp.clip(jnp.stack([ob, oc, ode, ln_as, ns, w]), *np.array([r[1:] for r in RANGE]).T)  # to the box
    x6 = (inside - e.bounds[:, 0]) / (e.bounds[:, 1] - e.bounds[:, 0])
    pca = []
    for gp in e.hmf_gps:
        d = x6[None, :] - e.hmf_x
        pca.append(jnp.sum(gp.scale * jnp.exp(-0.5 * jnp.einsum("ni,ij,nj->n", d, gp.a, d)) * gp.alpha))
    table = ((jnp.stack(pca) + e.hmf_means) @ e.hmf_eig + e.hmf_mean).reshape(21, 2)
    big_a = _not_a_knot(jnp.asarray(e.minus_z), table[:, 0] / 10, jnp.atleast_1d(-z))[0]
    small_a = _not_a_knot(jnp.asarray(e.minus_z), table[:, 1], jnp.atleast_1d(-z))[0]
    exponent = 10 ** (-((0.75 / np.log10(200 / 75.0)) ** 1.2))
    b = 2.57 * (1 + z) ** (-exponent)
    s = linear_growth(ode, w, z) / linear_growth(ode, w, 0.0) * sigma
    f = big_a * ((s / b) ** (-small_a) + 1) * jnp.exp(-1.19 / s**2)
    return jnp.log(f_to_num * f)


class MassFuncNishimichi19(MassFunc):
    r"""The Dark Emulator's mass function (Nishimichi et al. 2019), for 200m masses, as CCL's
    `MassFuncNishimichi19` (module docstring). $A_s$ must be given; with `extrapolate`, masses below
    $10^{12}\,h^{-1}M_\odot$ follow a power law (refused otherwise, as in CCL)."""

    mass_def: MassDef = eqx.field(static=True, converter=_mass_def, default="200m", kw_only=True)
    mass_def_strict: bool = eqx.field(static=True, default=True)
    extrapolate: bool = eqx.field(static=True, default=False)

    def _check_mass_def_strict(self, mass_def):  # CCL's
        return mass_def.name != "200m"

    def parameters(self, cosmo):
        """The Dark Emulator's six parameters, as CCL builds them."""
        if cosmo.A_s is None:
            raise ValueError("A_s must be provided to use the Dark Emulator halo mass function, as in CCL")
        ob, oc = cosmo.omega_b, cosmo.omega_cdm
        return jnp.stack(
            [ob, oc, 1 - (ob + oc + OMEGA_NU) / cosmo.h**2, jnp.log(cosmo.A_s * 1e10), cosmo.n_s, cosmo.w0]
        )

    def __call__(self, cosmo, M, a):
        params = self.parameters(cosmo)
        _check(params)
        z = 1 / jnp.asarray(a, dtype=float) - 1
        table = ln_dndm(params, z)
        lnm = jnp.log(jnp.asarray(_load().masses))
        mh = jnp.atleast_1d(jnp.asarray(M, dtype=float)) * cosmo.h
        low = mh < 1e12
        if not self.extrapolate and _known_true(low):
            raise RuntimeError(
                "Input mass range is not supported. The supported range is from 10^12 to 10^16 "
                "Msun/h; use extrapolate=True below it (as in CCL)"
            )
        anchors = _not_a_knot(lnm, table, jnp.log(jnp.array([1e12, 10**12.1])))
        slope = (anchors[1] - anchors[0]) / (0.1 * LN10)
        inside = _not_a_knot(lnm, table, jnp.log(jnp.clip(mh, 1e12, 1e16)))
        ln_n = jnp.where(low, anchors[0] + slope * (jnp.log(mh) - np.log(1e12)), inside)
        result = jnp.where(mh > 1e16, 0.0, jnp.exp(ln_n)) * mh * LN10 * cosmo.h**3
        return result[0] if jnp.ndim(M) == 0 else result


def _check(params):
    """Refuse a cosmology beyond the Dark Emulator's wider range, and say when one is outside its box (when the
    parameters are known numbers)."""
    try:
        values = [float(v) for v in params]
    except (TypeError, jax.errors.ConcretizationTypeError, jax.errors.TracerArrayConversionError):
        return
    for (name, low, high), (_, wide_low, wide_high), value in zip(RANGE, LINEAR_RANGE, values):
        if not wide_low <= value <= wide_high:
            raise RuntimeError(
                f"Cosmological parameters are out of supported range: {name} = {value:.6g} is outside "
                f"[{wide_low}, {wide_high}], the Dark Emulator's widest range"
            )
        if not low <= value <= high:
            logger.warning(
                "%s = %.6g is outside the Dark Emulator's range [%s, %s]: its mass-function coefficients "
                "are taken at the edge, as the Dark Emulator does",
                name,
                value,
                low,
                high,
            )


def _known_true(mask):
    """True if mask is a known array with a True entry (False when traced)."""
    try:
        return bool(np.any(np.asarray(mask)))
    except (TypeError, jax.errors.ConcretizationTypeError, jax.errors.TracerArrayConversionError):
        return False
