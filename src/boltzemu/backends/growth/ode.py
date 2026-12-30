"""Growth factor with radiation: the reference solution of the growth equation.

In x = ln a, with primes d/dx,

    D'' + (2 + d ln H / d ln a) D' - 3/2 Omega_m(a) D = 0,

with the full expansion history of background.Expansion (radiation, massive neutrinos, dark
energy); in modified gravity the source is multiplied by 1 + mu(a) (boltzemu.modified_gravity).
CCL's growth, the only one Cosmology uses (clustering="matter", the default): the massive neutrinos cluster with
the rest of the matter, their full density counted. clustering="cb" keeps the source to cold dark matter and baryons
(3/2 Omega_cb(a)), the growth on scales well below the neutrinos' free-streaming length; it is there to compare with
CLASS's scale-independent growth, and nothing in Cosmology uses it. It starts at
GROWTH.ode_a_initial, deep in radiation domination, on the growing mode of the matter-radiation era
(Meszaros), D = a + 2 a_eq / 3, a_eq = Omega_rel / Omega_cb (all relativistic species at that time),
which tends to D = a in matter domination
(before Lambda). Integrated with a fixed-step RK4 in JAX, so jit and grad apply; D at any a is
interpolated (cubic Hermite) from the stored trajectory.
"""

import jax
import jax.numpy as jnp
import numpy as np

from boltzemu import compiled
from boltzemu.background import Expansion
from boltzemu.constants import GROWTH

_X = jnp.linspace(np.log(GROWTH.ode_a_initial), 0.0, GROWTH.ode_steps + 1)


CLUSTERING = ("cb", "matter")


def _rhs(x, y, expansion, clustering="matter"):
    a = jnp.exp(x)
    growth, growth_prime = y  # D and dD/dln a
    omega = expansion.omega_cb_of_a(a) if clustering == "cb" else expansion.omega_matter_of_a(a)
    source = 1.5 * omega * expansion.growth_source(a)
    return jnp.stack([growth_prime, -(2 + expansion.dlnh_dlna(a)) * growth_prime + source * growth])


@compiled.jit
def trajectory(omega_m, omega_r, expansion=None, clustering="matter", ccl_start=False):
    """D and dD/dln a on the grid _X (flat LCDM from omega_m and omega_r, or a general expansion); clustering
    "cb" (cold dark matter and baryons) or "matter" (with the massive neutrinos). Compiled once for each kind of
    expansion (`boltzemu.compiled`), so that the integration is not compiled again for each new cosmology. With
    `ccl_start`, CCL's initial conditions in place of the growing mode: D = a and dD/da = 1 at the same a."""
    if clustering not in CLUSTERING:
        raise ValueError(f"clustering must be one of {CLUSTERING}")
    expansion = Expansion(omega_cb=omega_m, omega_r=omega_r) if expansion is None else expansion
    a0 = jnp.exp(_X[0])
    # at a0 massive neutrinos are still relativistic: they count as radiation for the initial growing mode
    relativistic = expansion.omega_r + expansion.omega_nu(a0) * a0**4
    a_eq = relativistic / expansion.omega_cb
    y0 = jnp.stack([a0, a0]) if ccl_start else jnp.stack([a0 + 2 * a_eq / 3, a0])
    step = _X[1] - _X[0]

    def rk4(y, x):
        k1 = _rhs(x, y, expansion, clustering)
        k2 = _rhs(x + step / 2, y + step / 2 * k1, expansion, clustering)
        k3 = _rhs(x + step / 2, y + step / 2 * k2, expansion, clustering)
        k4 = _rhs(x + step, y + step * k3, expansion, clustering)
        y_next = y + step / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        return y_next, y_next

    _, ys = jax.lax.scan(rk4, y0, _X[:-1])
    return jnp.concatenate([y0[None], ys])


def growth_of_a(a, omega_m, omega_r, expansion=None, clustering="matter"):
    """D(a) for an array of scale factors a (cubic Hermite interpolation in ln a); clustering as for trajectory."""
    return interpolated(trajectory(omega_m, omega_r, expansion, clustering), a)


def interpolated(ys, a):
    """D(a) for an array of scale factors a from a `trajectory` ys (cubic Hermite interpolation in ln a)."""
    x = jnp.log(jnp.atleast_1d(jnp.asarray(a, dtype=float)))
    step = _X[1] - _X[0]
    i = jnp.clip(((x - _X[0]) / step).astype(int), 0, GROWTH.ode_steps - 1)
    t = (x - _X[i]) / step
    left, right = ys[i, 0], ys[i + 1, 0]  # D at the grid points around x
    slope_left, slope_right = ys[i, 1] * step, ys[i + 1, 1] * step
    return (
        (2 * t**3 - 3 * t**2 + 1) * left
        + (t**3 - 2 * t**2 + t) * slope_left
        + (-2 * t**3 + 3 * t**2) * right
        + (t**3 - t**2) * slope_right
    )


def growth_rate(a, omega_m, omega_r, expansion=None):
    """f = d ln D / d ln a for an array of scale factors (derivative of the interpolated solution)."""

    def log_d(x):
        return jnp.log(growth_of_a(jnp.exp(x), omega_m, omega_r, expansion)[0])

    return jax.vmap(jax.grad(log_d))(jnp.log(jnp.atleast_1d(jnp.asarray(a, dtype=float))))


def rate_of_a(a, expansion, clustering="matter"):
    """f = d ln D / d ln a for an array of scale factors from one integration: D'/D of the trajectory,
    interpolated in ln a (cheaper than growth_rate for many a)."""
    ys = trajectory(None, None, expansion, clustering)
    x = jnp.log(jnp.atleast_1d(jnp.asarray(a, dtype=float)))
    return jnp.interp(x, _X, ys[:, 1] / ys[:, 0])


def _neutrino_w(x, expansion):
    """The equation of state of the massive neutrinos at ln a = x."""
    a = jnp.exp(x)
    rho = expansion.omega_nu(a)
    return (rho - expansion.omega_nu_matter(a)) / (3 * jnp.where(rho > 0, rho, 1.0))


def _superhorizon_rhs(x, y, expansion):
    r"""The $k \to 0$ equation: each species sources the growth with $(1 + 3 c_a^2)(1 + w)$, its adiabatic density
    contrast over that of matter (synchronous gauge) and the pressure perturbation, with the adiabatic sound speed
    $c_a^2 = w - w' / [3 (1 + w)]$: 1 for matter, 8/3 for radiation."""
    a = jnp.exp(x)
    growth, growth_prime = y
    e2 = expansion.hubble_ratio(a) ** 2
    radiation = expansion.omega_r * a**-4 / e2  # photons and massless neutrinos
    rho = expansion.omega_nu(a)
    w, w_prime = jax.jvp(lambda t: _neutrino_w(t, expansion), (x,), (jnp.ones_like(x),))  # massive neutrinos
    sound_speed = w - w_prime / (3 * (1 + w))
    neutrinos = rho / e2 * (1 + 3 * sound_speed) * (1 + w)
    source = 1.5 * (expansion.omega_cb_of_a(a) * expansion.growth_source(a) + 8 / 3 * radiation + neutrinos)
    return jnp.stack([growth_prime, -(2 + expansion.dlnh_dlna(a)) * growth_prime + source * growth])


@compiled.jit
def superhorizon_growth_today(expansion):
    r"""The growth today of the mode outside the horizon, $k \to 0$, in the synchronous gauge (CLASS's), normalised
    as $D = a$ in matter domination: what the $A_s$ normalisation of $P(k)$ needs.

    Outside the horizon the perturbations of the radiation source the growth too, $\delta\rho + 3\delta p$ counting
    $\tfrac{8}{3} \rho_r \delta$, so that

    $$
    D'' + \left(2 + \frac{d\ln H}{d\ln a}\right) D' = \frac{3}{2} \sum_x \Omega_x(a)\, (1 + 3 c_{a,x}^2)(1 + w_x)\, D,
    $$

    with the adiabatic sound speed of each species,

    $$
    c_a^2 = w - \frac{dw/d\ln a}{3 (1 + w)},
    $$

    which differs from $w$ while the massive neutrinos become non-relativistic. This growth differs from the growth
    inside the horizon at order $a_\mathrm{eq}$ (0.1% today). Its growing mode in radiation domination,

    $$
    f = y^2 (1 - 0.7 y + \dots), \qquad y = \frac{a}{a_\mathrm{eq}},
    $$

    tends to $\tfrac{8}{5} y$ in
    matter domination: it starts at $D = \tfrac{5}{8} a_\mathrm{eq} f$. Dark energy is taken to be smooth: with
    $w \neq -1$ CLASS's perturbations of the fluid (PPF) change the amplitude outside the horizon by a few tenths of
    a percent (0.7% for $w_0 = -0.9$), which normalising by $\sigma_8$ avoids.
    """
    x = jnp.linspace(np.log(GROWTH.ode_a_initial), 0.0, GROWTH.superhorizon_steps + 1)
    a0 = jnp.exp(x[0])
    relativistic = expansion.omega_r + expansion.omega_nu(a0) * a0**4
    a_eq = relativistic / expansion.omega_cb
    y = a0 / a_eq  # the mode to next order: f = y^2 (1 - 0.7 y), D = 5/8 a_eq f
    y0 = 5 / 8 * a_eq * jnp.stack([y**2 * (1 - 0.7 * y), 2 * y**2 - 2.1 * y**3])
    step = x[1] - x[0]

    def rk4(y, xi):
        k1 = _superhorizon_rhs(xi, y, expansion)
        k2 = _superhorizon_rhs(xi + step / 2, y + step / 2 * k1, expansion)
        k3 = _superhorizon_rhs(xi + step / 2, y + step / 2 * k2, expansion)
        k4 = _superhorizon_rhs(xi + step, y + step * k3, expansion)
        return y + step / 6 * (k1 + 2 * k2 + 2 * k3 + k4), None

    y, _ = jax.lax.scan(rk4, y0, x[:-1])
    return y[0]


def ccl_normalisation(cosmo, clustering="matter"):
    r"""The constant that turns boltzemu's growth into CCL's `growth_factor_unnorm`.

    boltzemu's growth starts on the growing mode, so that $D = a$ deep in matter domination. CCL starts the same
    equation at $a_i = 10^{-6}$ (`GROWTH.ode_a_initial`, CCL's `EPS_SCALEFAC_GROWTH`) with $D = a_i$ and $dD/da = 1$,
    the conditions of matter domination, deep in radiation domination: its growth is boltzemu's times a constant
    smaller than one (1/37 for $\Omega_m = 0.3$), and equals $a$ only at $a_i$.
    """
    clustering = clustering if cosmo.n_massive_nu else "cb"
    ours = trajectory(None, None, cosmo.expansion, clustering)
    theirs = trajectory(None, None, cosmo.expansion, clustering, ccl_start=True)
    return theirs[-1, 0] / ours[-1, 0]


def solve(cosmo, clustering="matter"):
    """The `trajectory` of a Cosmology, with its full expansion history; clustering as for trajectory (the same
    without massive neutrinos)."""
    return trajectory(None, None, cosmo.expansion, clustering if cosmo.n_massive_nu else "cb")


def growth(cosmo, z, clustering="matter"):
    """D(z) for a Cosmology; clustering as for `solve`."""
    return interpolated(solve(cosmo, clustering), 1.0 / (1.0 + jnp.asarray(z, dtype=float)))
