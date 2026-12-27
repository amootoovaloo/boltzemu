r"""Concentration-mass relations, and the conversion between mass definitions (NFW). See the `halos` package
docstring."""


import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from boltzemu.constants import PHYSICS
from boltzemu.jaxccl import power
from boltzemu.jaxccl.halos.massdef import (
    HMIngredients,
    MassDef,
    MassDef200c,
    MassDef500c,
    MassDefVir,
    _delta_c,
    _mass_def,
    _omega_m0,
    _sigma_and_slope,
    lagrangian_radius,
    omega_m_of_a,
    sigma_m,
)

# ------------------------------------------------------------------------------------------------------------
# concentration and profile


class Concentration(HMIngredients):
    r"""A concentration-mass relation of one's own, CCL's `Concentration`: subclass it and define
    `_concentration(cosmo, M, a)`, $c(M)$ for masses $M$ in $M_\odot$. Called as `concentration(cosmo, M, a)`.

    Example:
        ```python
        class PowerLaw(bp.halos.Concentration):
            def _concentration(self, cosmo, M, a):
                return 5 * (M / 1e14) ** -0.1
        ```
    """

    mass_def: MassDef = eqx.field(static=True, default=MassDef200c, converter=_mass_def, kw_only=True)

    def _concentration(self, cosmo, M, a):  # noqa: N803 (CCL's names)
        raise NotImplementedError(f"{type(self).__name__} defines no _concentration")

    def __call__(self, cosmo, M, a):  # noqa: N803 (CCL's names)
        return self._concentration(cosmo, jnp.asarray(M, dtype=float), a)

_DUFFY_08 = {"vir": (7.85, -0.081, -0.71), "200m": (10.14, -0.081, -1.01), "200c": (5.71, -0.084, -0.47)}


class ConcentrationDuffy08(Concentration):
    r"""The concentration-mass relation of Duffy et al. (2008), for `"vir"`, `"200m"` or `"200c"` masses.

    $$
    c(M) = A \left(\frac{M h}{2 \times 10^{12} M_\odot}\right)^B a^{-C},
    $$

    with CCL's correction factor `fc_bar` applied to $A$.
    """

    mass_def: MassDef = eqx.field(static=True, default=MassDef200c, converter=_mass_def, kw_only=True)
    fc_bar: float = 1.0

    def __check_init__(self):
        if self.mass_def.name not in _DUFFY_08:
            raise ValueError(f"Duffy et al. (2008) is defined for {tuple(_DUFFY_08)} masses only")

    def __call__(self, cosmo, m, a):
        big_a, big_b, big_c = _DUFFY_08[self.mass_def.name]
        return self.fc_bar * big_a * (jnp.asarray(m) * cosmo.h * 5e-13) ** big_b * a ** (-big_c)


# ------------------------------------------------------------------------------------------------------------
# concentrations beyond Duffy et al. and the conversion between mass definitions


def _nfw_mass(c):
    return jnp.log(1 + c) - c / (1 + c)


def _solve_increasing(function, target, ln_low, ln_high, steps=60):
    """x > 0 with function(x) = target (function increasing), by bisection in ln x and one Newton step (whose
    derivative is the implicit one, as halofit's nonlinear scale)."""
    target = jnp.asarray(target, dtype=float)

    def step(_, bounds):
        low, high = bounds
        middle = (low + high) / 2
        above = function(jnp.exp(middle)) > target
        return jnp.where(above, low, middle), jnp.where(above, middle, high)

    low, high = jax.lax.fori_loop(0, steps, step, (jnp.full_like(target, ln_low), jnp.full_like(target, ln_high)))
    x = jax.lax.stop_gradient(jnp.exp((low + high) / 2))
    value, slope = jax.jvp(function, (x,), (jnp.ones_like(x),))
    return x - (value - target) / slope


def convert_concentration(cosmo, *, c_old, Delta_old, Delta_new):  # noqa: N803 (CCL's names)
    r"""The NFW concentration at overdensity $\Delta_\mathrm{new}$ of a halo of concentration $c_\mathrm{old}$ at
    $\Delta_\mathrm{old}$, both with respect to the same density.

    Notes:
        The solution of

        $$
        \begin{gathered}
        \frac{\Delta_\mathrm{new}\, c_\mathrm{new}^3}{m(c_\mathrm{new})} = \frac{\Delta_\mathrm{old}\,
        c_\mathrm{old}^3}{m(c_\mathrm{old})}, \\
        m(c) = \ln(1 + c) - \frac{c}{1 + c}.
        \end{gathered}
        $$
    """
    c_old = jnp.asarray(c_old, dtype=float)
    target = Delta_old * c_old**3 / _nfw_mass(c_old) / Delta_new
    return _solve_increasing(lambda c: c**3 / _nfw_mass(c), target, np.log(1e-3), np.log(1e4))


def mass_translator(*, mass_in, mass_out, concentration):
    r"""A function (cosmo, m, a) giving the mass in `mass_out` of halos of mass `m` in `mass_in`, for NFW profiles of
    the given concentration (CCL's `mass_translator`): an object, or its name (`"Duffy08"`) for one with `mass_in`.
    As in CCL, the concentration must be one for `mass_in` masses.
    """
    mass_in, mass_out = _mass_def(mass_in), _mass_def(mass_out)
    concentration = Concentration.create_instance(concentration, mass_def=mass_in)
    if getattr(concentration, "mass_def", mass_in).name != mass_in.name:
        raise ValueError("mass_def of concentration doesn't match mass_in")

    def overdensity(mass_def, cosmo, a):
        r"""$\Delta$ with respect to the critical density."""
        delta = mass_def.get_delta(cosmo, a)
        return delta if mass_def.rho_type == "critical" else delta * omega_m_of_a(cosmo, a)

    def translate(cosmo, m, a):
        if mass_in == mass_out:
            return jnp.asarray(m, dtype=float)
        c_in = concentration(cosmo, m, a)
        delta_in, delta_out = overdensity(mass_in, cosmo, a), overdensity(mass_out, cosmo, a)
        c_out = convert_concentration(cosmo, c_old=c_in, Delta_old=delta_in, Delta_new=delta_out)
        return jnp.asarray(m, dtype=float) * delta_out / delta_in * (c_out / c_in) ** 3

    return translate


class ConcentrationConstant(Concentration):
    r"""A constant concentration, $c(M) = c$."""

    c: float = 1.0
    mass_def: MassDef = eqx.field(static=True, default=MassDef200c, converter=_mass_def, kw_only=True)

    def __call__(self, cosmo, m, a):
        return jnp.full_like(jnp.asarray(m, dtype=float), self.c)


class ConcentrationKlypin11(Concentration):
    r"""The concentration-mass relation of Klypin et al. (2011), for virial masses:

    $$
    c(M) = 9.6 \left(\frac{M h}{10^{12} M_\odot}\right)^{-0.075}.
    $$
    """

    mass_def: MassDef = eqx.field(static=True, default=MassDefVir, converter=_mass_def, kw_only=True)

    def __check_init__(self):
        if self.mass_def.name != "vir":
            raise ValueError("Klypin et al. (2011) is defined for virial masses only")

    def __call__(self, cosmo, m, a):
        return 9.6 * (jnp.asarray(m) * cosmo.h * 1e-12) ** -0.075


_BHATTACHARYA_13 = {"vir": (7.7, 0.9, -0.29), "200m": (9.0, 1.15, -0.29), "200c": (5.9, 0.54, -0.35)}


class ConcentrationBhattacharya13(Concentration):
    r"""The concentration of Bhattacharya et al. (2013), $c = A\, D(a)^B \nu^C$ with $\nu = \delta_c / \sigma(M)$, for
    `"vir"`, `"200m"` or `"200c"` masses.
    """

    mass_def: MassDef = eqx.field(static=True, default=MassDef200c, converter=_mass_def, kw_only=True)

    def __check_init__(self):
        if self.mass_def.name not in _BHATTACHARYA_13:
            raise ValueError(f"Bhattacharya et al. (2013) is defined for {tuple(_BHATTACHARYA_13)} masses only")

    def __call__(self, cosmo, m, a):
        big_a, big_b, big_c = _BHATTACHARYA_13[self.mass_def.name]
        nu = _delta_c(cosmo, a, True) / sigma_m(cosmo, m, a)
        return big_a * power.growth_factor(cosmo, a)[0] ** big_b * nu**big_c


class ConcentrationPrada12(Concentration):
    r"""The concentration of Prada et al. (2012), for 200c masses."""

    mass_def: MassDef = eqx.field(static=True, default=MassDef200c, converter=_mass_def, kw_only=True)

    def __check_init__(self):
        if self.mass_def.name != "200c":
            raise ValueError("Prada et al. (2012) is defined for 200c masses only")

    @staticmethod
    def _form(x, x0, v0, v1, v2):
        return v0 + (v1 - v0) * (jnp.arctan(v2 * (x - x0)) / np.pi + 0.5)

    def __call__(self, cosmo, m, a):
        def c_min(x):
            return self._form(x, 0.424, 3.681, 5.033, 6.948)

        def i_min(x):
            return self._form(x, 0.526, 1.047, 1.646, 7.386)

        x = a * (cosmo.expansion.omega_de(1.0) / _omega_m0(cosmo)) ** (1 / 3)
        b0, b1 = c_min(x) / c_min(1.393), i_min(x) / i_min(1.393)
        sigma = b1 * sigma_m(cosmo, m, a)
        return b0 * 2.881 * ((sigma / 1.257) ** 1.022 + 1) * jnp.exp(0.06 / sigma**2)


class ConcentrationDiemer15(Concentration):
    r"""The concentration of Diemer & Kravtsov (2015), for 200c masses: from $\nu$ and the slope $n$ of $P_\mathrm{lin}$
    at $k = 2\pi / R_L$, with $R_L$ the Lagrangian radius.
    """

    mass_def: MassDef = eqx.field(static=True, default=MassDef200c, converter=_mass_def, kw_only=True)

    def __check_init__(self):
        if self.mass_def.name != "200c":
            raise ValueError("Diemer & Kravtsov (2015) is defined for 200c masses only")

    def __call__(self, cosmo, m, a):
        ln_k = jnp.log(2 * np.pi / lagrangian_radius(cosmo, m))
        _, n = jax.jvp(lambda x: jnp.log(power.linear_power(cosmo, jnp.exp(x), a)[0]), (ln_k,), (jnp.ones_like(ln_k),))
        nu = PHYSICS.delta_c_eds / sigma_m(cosmo, m, a)
        floor, nu0 = 6.58 + 1.27 * n, 7.28 + 1.56 * n
        return 0.5 * floor * ((nu0 / nu) ** 1.08 + (nu / nu0) ** 1.77)


_ISHIYAMA_21 = {(True, True, 200): (1.79, 2.15, 2.06, 0.88, 9.24, 0.51),
                (True, False, 200): (1.1, 2.3, 1.64, 1.72, 3.6, 0.32),
                (False, True, 200): (0.6, 2.14, 2.63, 1.69, 6.36, 0.37),
                (False, False, 200): (1.19, 2.54, 1.33, 4.04, 1.21, 0.22),
                (True, True, "vir"): (2.4, 2.27, 1.8, 0.56, 13.24, 0.079),
                (True, False, "vir"): (0.76, 2.34, 1.82, 1.83, 3.52, -0.18),
                (False, True, "vir"): (1.22, 2.52, 1.87, 2.13, 4.19, -0.017),
                (False, False, "vir"): (1.64, 2.67, 1.23, 3.92, 1.3, -0.19),
                (False, True, 500): (0.38, 1.44, 3.41, 2.86, 2.99, 0.42),
                (False, False, 500): (1.83, 1.95, 1.17, 3.57, 0.91, 0.26)}


class ConcentrationIshiyama21(Concentration):
    r"""The concentration of Ishiyama et al. (2021), for `"vir"`, `"200c"` or `"500c"` masses.

    For relaxed halos only, or from the maximum circular velocity (`Vmax`, not with 500c), as in CCL.
    """

    mass_def: MassDef = eqx.field(static=True, default=MassDef500c, converter=_mass_def, kw_only=True)
    relaxed: bool = eqx.field(static=True, default=False)
    Vmax: bool = eqx.field(static=True, default=False)  # noqa: N815 (CCL's name)

    def _key(self):
        delta = self.mass_def.delta if isinstance(self.mass_def.delta, str) else int(self.mass_def.delta)
        return (self.Vmax, self.relaxed, delta)

    def __check_init__(self):
        if self.mass_def.name not in ("vir", "200c", "500c") or self._key() not in _ISHIYAMA_21:
            raise ValueError("Ishiyama et al. (2021) is defined for vir, 200c and 500c masses (500c not with Vmax)")

    def __call__(self, cosmo, m, a):
        kappa, a0, a1, b0, b1, c_alpha = _ISHIYAMA_21[self._key()]
        m = jnp.asarray(m, dtype=float)
        nu = 1.686 / sigma_m(cosmo, m, a)
        _, slope = _sigma_and_slope(cosmo, kappa**3 * m, a)                  # d ln sigma / d log10 M
        n_eff = -2 * 3 * slope / np.log(10) - 3                                # -2 d ln sigma / d ln R - 3
        alpha_eff = power.growth_rate(cosmo, a)[0]
        big_a, big_b = a0 * (1 + a1 * (n_eff + 3)), b0 * (1 + b1 * (n_eff + 3))
        target = big_a / nu * (1 + nu**2 / big_b)

        def g_of_x(x):
            return x / _nfw_mass(x) ** ((5 + n_eff) / 6)

        return (1 - c_alpha * (1 - alpha_eff)) * _solve_increasing(g_of_x, target, np.log(0.05), np.log(200.0))
