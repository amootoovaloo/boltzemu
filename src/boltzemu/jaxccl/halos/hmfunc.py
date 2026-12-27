r"""Mass functions, $dn/d\log_{10} M$ in $\mathrm{Mpc}^{-3}$. See the `halos` package docstring.

Each is written as its multiplicity function $f(\sigma)$:

$$
\frac{dn}{d\log_{10} M} = f(\sigma) \frac{\bar\rho_m}{M} \left|\frac{d\ln\sigma}{d\log_{10} M}\right|.
$$
"""


import equinox as eqx
import jax.numpy as jnp
import numpy as np

from boltzemu.constants import PHYSICS
from boltzemu.jaxccl.halos.massdef import (
    HMIngredients,
    MassDef,
    MassDef200m,
    MassDefFof,
    _delta_c,
    _mass_def,
    _sigma_and_slope,
    omega_m_of_a,
    rho_m,
)

# ------------------------------------------------------------------------------------------------------------
# mass functions


class MassFunc(HMIngredients):
    r"""A mass function of one's own, CCL's `MassFunc`: subclass it and define the multiplicity function
    `_get_fsigma(cosmo, sigM, a, lnM)`, $f(\sigma)$ at $\sigma(M)$ and $\ln M$ (arrays of the masses).

    Called as `mass_function(cosmo, M, a)`, it gives $dn/d\log_{10} M$ in $\mathrm{Mpc}^{-3}$ (module
    docstring).

    Example:
        ```python
        class PressSchechter(bp.halos.MassFunc):
            def _get_fsigma(self, cosmo, sigM, a, lnM):
                nu = 1.68647 / sigM
                return jnp.sqrt(2 / jnp.pi) * nu * jnp.exp(-nu**2 / 2)
        ```
    """

    mass_def: MassDef = eqx.field(static=True, default=MassDef200m, converter=_mass_def, kw_only=True)
    mass_def_strict: bool = eqx.field(static=True, default=True, kw_only=True)   # CCL's: False lets any definition

    def _get_fsigma(self, cosmo, sigM, a, lnM):  # noqa: N803 (CCL's names)
        raise NotImplementedError(f"{type(self).__name__} defines no _get_fsigma")

    def __call__(self, cosmo, M, a):  # noqa: N803 (CCL's names)
        sigma, slope = _sigma_and_slope(cosmo, M, a)
        ln_m = jnp.log(jnp.asarray(M, dtype=float))
        return self._get_fsigma(cosmo, sigma, a, ln_m) * rho_m(cosmo) * -slope / jnp.asarray(M)


_TINKER_DELTA = np.log10([200.0, 300.0, 400.0, 600.0, 800.0, 1200.0, 1600.0, 2400.0, 3200.0])


def _tinker(table, log_delta):
    return jnp.interp(log_delta, _TINKER_DELTA, jnp.asarray(table))


class MassFuncTinker08(MassFunc):
    r"""The mass function of Tinker et al. (2008), for spherical-overdensity masses:

    $$
    f(\sigma) = A \left[\left(\frac{\sigma}{b}\right)^{-a} + 1\right] e^{-c/\sigma^2},
    $$

    with $A$, $a$, $b$ and $c$ interpolated in $\log_{10}\Delta_m$ and evolving with redshift, as in the paper.
    """

    mass_def: MassDef = eqx.field(static=True, default=MassDef200m, converter=_mass_def, kw_only=True)

    def _get_fsigma(self, cosmo, sigma, a, ln_m=None):
        ld = jnp.log10(self.mass_def.delta_m(cosmo, a))
        big_a = _tinker([0.186, 0.2, 0.212, 0.218, 0.248, 0.255, 0.26, 0.26, 0.26], ld) * a**0.14
        small_a = _tinker([1.47, 1.52, 1.56, 1.61, 1.87, 2.13, 2.3, 2.53, 2.66], ld) * a**0.06
        d = 10.0 ** (-((0.75 / (ld - np.log10(75.0))) ** 1.2))
        b = _tinker([2.57, 2.25, 2.05, 1.87, 1.59, 1.51, 1.46, 1.44, 1.41], ld) * a**d
        c = _tinker([1.19, 1.27, 1.34, 1.45, 1.58, 1.8, 1.97, 2.24, 2.44], ld)
        return big_a * ((b / sigma) ** small_a + 1) * jnp.exp(-c / sigma**2)

    def _check_mass_def_strict(self, mass_def):  # CCL's
        return mass_def.delta == "fof"


class MassFuncTinker10(MassFunc):
    r"""The mass function of Tinker et al. (2010), for spherical-overdensity masses; `norm_all_z` normalises it at every
    redshift.
    """

    mass_def: MassDef = eqx.field(static=True, default=MassDef200m, converter=_mass_def, kw_only=True)
    norm_all_z: bool = eqx.field(static=True, default=False)

    def _get_fsigma(self, cosmo, sigma, a, ln_m=None):
        ld = jnp.log10(self.mass_def.delta_m(cosmo, a))
        nu = 1.686 / sigma                                         # CCL's 'EdS_approx' threshold
        a_fit = jnp.clip(a, 0.25, 1.0)
        eta = _tinker([-0.243, -0.261, -0.261, -0.273, -0.278, -0.301, -0.301, -0.319, -0.336], ld) * a_fit**-0.27
        beta = _tinker([0.589, 0.585, 0.544, 0.543, 0.564, 0.623, 0.637, 0.673, 0.702], ld) * a_fit**-0.2
        gamma = _tinker([0.864, 0.922, 0.987, 1.09, 1.2, 1.34, 1.5, 1.68, 1.81], ld) * a_fit**0.01
        phi = _tinker([-0.729, -0.789, -0.91, -1.05, -1.2, -1.26, -1.45, -1.5, -1.49], ld) * a_fit**0.08
        alpha = _tinker([0.368, 0.363, 0.385, 0.389, 0.393, 0.365, 0.379, 0.355, 0.327], ld)
        if self.norm_all_z:
            z = 1 / a_fit - 1
            p = _tinker([-0.158, -0.195, -0.213, -0.254, -0.281, -0.349, -0.367, -0.435, -0.504], ld)
            q = _tinker([0.0128, 0.0128, 0.0143, 0.0154, 0.0172, 0.0174, 0.0199, 0.0203, 0.0205], ld)
            alpha = alpha * jnp.exp(z * (p + q * z))
        return nu * alpha * (1 + (beta * nu) ** (-2 * phi)) * nu ** (2 * eta) * jnp.exp(-0.5 * gamma * nu**2)

    def _check_mass_def_strict(self, mass_def):  # CCL's
        return mass_def.delta == "fof"


class MassFuncSheth99(MassFunc):  # default FoF masses, as CCL
    r"""The mass function of Sheth & Tormen (1999); `use_delta_c_fit` takes the threshold $\delta_c$ of Nakamura & Suto
    (1997).
    """

    mass_def: MassDef = eqx.field(static=True, default=MassDefFof, converter=_mass_def, kw_only=True)
    use_delta_c_fit: bool = eqx.field(static=True, default=False)

    def _get_fsigma(self, cosmo, sigma, a, ln_m=None):
        nu = _delta_c(cosmo, a, self.use_delta_c_fit) / sigma
        return nu * 0.21615998645 * (1 + (0.707 * nu**2) ** -0.3) * jnp.exp(-0.707 * nu**2 / 2)

    def _check_mass_def_strict(self, mass_def):  # CCL's
        return mass_def.delta != "fof"


class MassFuncPress74(MassFunc):  # default FoF masses, as CCL
    r"""The mass function of Press & Schechter (1974):

    $$
    f(\sigma) = \sqrt{\frac{2}{\pi}}\, \frac{\delta_c}{\sigma}\, e^{-\delta_c^2 / 2\sigma^2}.
    $$
    """

    mass_def: MassDef = eqx.field(static=True, default=MassDefFof, converter=_mass_def, kw_only=True)

    def _get_fsigma(self, cosmo, sigma, a, ln_m=None):
        nu = PHYSICS.delta_c_eds / sigma
        return np.sqrt(2 / np.pi) * nu * jnp.exp(-0.5 * nu**2)

    def _check_mass_def_strict(self, mass_def):  # CCL's
        return mass_def.delta != "fof"


class MassFuncWatson13(MassFunc):
    r"""The mass function of Watson et al. (2013): friends-of-friends (`mass_def=\"fof\"`) or spherical overdensity."""

    mass_def: MassDef = eqx.field(static=True, default=MassDef200m, converter=_mass_def, kw_only=True)

    def _get_fsigma(self, cosmo, sigma, a, ln_m=None):
        if self.mass_def.delta == "fof":
            return 0.282 * ((1.406 / sigma) ** 2.163 + 1.0) * jnp.exp(-1.21 / sigma**2)
        om = omega_m_of_a(cosmo, a)
        early = a < 1 / 7
        today = a == 1.0
        big_a = jnp.where(today, 0.194, jnp.where(early, 0.563, om * (1.097 * a**3.216 + 0.074)))
        small_a = jnp.where(today, 1.805, jnp.where(early, 3.81, om * (5.907 * a**3.058 + 2.349)))
        b = jnp.where(today, 2.267, jnp.where(early, 0.874, om * (3.136 * a**3.599 + 2.344)))
        c = jnp.where(today, 1.287, jnp.where(early, 1.453, 1.318))
        f_178 = big_a * ((b / sigma) ** small_a + 1.0) * jnp.exp(-c / sigma**2)
        delta_178 = self.mass_def.delta / 178                     # Delta itself, as in CCL
        gamma = (jnp.exp(0.023 * (delta_178 - 1.0)) * delta_178 ** (-0.456 * om - 0.139)
                 * jnp.exp(0.072 * (1.0 - delta_178) / sigma**2.13))
        return f_178 * gamma

    def _check_mass_def_strict(self, mass_def):  # CCL's
        return mass_def.name == "vir"


_DESPALI_16 = {True: (0.3953, -0.1768, 0.7057, 0.2125, 0.3268, 0.2206, 0.1937, -0.0457),
               False: (0.3292, -0.1362, 0.7665, 0.2263, 0.4332, 0.2488, 0.2554, -0.1151)}


class MassFuncDespali16(MassFunc):
    r"""The mass function of Despali et al. (2016), for any overdensity; `ellipsoidal` uses their fit with ellipsoidal
    halo finding.
    """

    mass_def: MassDef = eqx.field(static=True, default=MassDef200m, converter=_mass_def, kw_only=True)
    ellipsoidal: bool = eqx.field(static=True, default=False)

    def _get_fsigma(self, cosmo, sigma, a, ln_m=None):
        a0, a1, b0, b1, b2, p0, p1, p2 = _DESPALI_16[self.ellipsoidal]
        x = jnp.log10(self.mass_def.get_delta(cosmo, a) / self.mass_def.get_delta_vir(cosmo, a))
        big_a, small_a, p = a0 + a1 * x, b0 + b1 * x + b2 * x**2, p0 + p1 * x + p2 * x**2
        nu_p = small_a * (_delta_c(cosmo, a, True) / sigma) ** 2
        return 2.0 * big_a * jnp.sqrt(nu_p / 2.0 / np.pi) * jnp.exp(-0.5 * nu_p) * (1.0 + nu_p ** (-p))

    def _check_mass_def_strict(self, mass_def):  # CCL's
        return mass_def.delta == "fof"


_BOCQUET_16 = {(True, "200m"): (0.228, 2.15, 1.69, 1.3, 0.285, -0.058, -0.366, -0.045),
               (False, "200m"): (0.175, 1.53, 2.55, 1.19, -0.012, -0.04, -0.194, -0.021),
               (True, "200c"): (0.202, 2.21, 2.0, 1.57, 1.147, 0.375, -1.074, -0.196),
               (False, "200c"): (0.222, 1.71, 2.24, 1.46, 0.269, 0.321, -0.621, -0.153),
               (True, "500c"): (0.18, 2.29, 2.44, 1.97, 1.088, 0.15, -1.008, -0.322),
               (False, "500c"): (0.241, 2.18, 2.35, 2.02, 0.37, 0.251, -0.698, -0.31)}


class MassFuncBocquet16(MassFunc):
    r"""The mass function of Bocquet et al. (2016), for 200m, 200c or 500c masses; `hydro` uses their hydrodynamical
    simulations.
    """

    mass_def: MassDef = eqx.field(static=True, default=MassDef200m, converter=_mass_def, kw_only=True)
    hydro: bool = eqx.field(static=True, default=True)

    def _get_fsigma(self, cosmo, sigma, a, ln_m=None):
        a0, s0, b0, c0, az, sz, bz, cz = _BOCQUET_16[(self.hydro, self.mass_def.name)]
        zp1 = 1 / a
        f = (a0 * zp1**az * ((sigma / (b0 * zp1**bz)) ** (-s0 * zp1**sz) + 1.0)
             * jnp.exp(-c0 * zp1**cz / sigma**2))
        z, om = 1 / a - 1, omega_m_of_a(cosmo, a)
        if self.mass_def.name == "200c":
            gamma = 0.0354 + om**0.09 + (0.0456 + 0.0268 / om) * jnp.exp(-(((0.721 + 0.035 / om) - z)
                                                                              / (0.628 + 0.164 / om)) ** 2)
            f = f * (gamma + (-0.0167 + 0.0218 * om + (0.00652 - 0.00686 * om) * z) * ln_m)
        elif self.mass_def.name == "500c":
            alpha2 = -0.365 + 0.254 / om
            alpha = (0.88 + 0.329 * om) * ((1.0 + 0.0431 / om) * z + alpha2) / (z + alpha2)
            f = f * (alpha + (-0.017 + 0.00374 * om) * ln_m)
        return f

    _mass_def_strict_always = True

    def _check_mass_def_strict(self, mass_def):  # CCL's
        return mass_def.name not in ("200m", "200c", "500c")


class MassFuncAngulo12(MassFunc):
    r"""The mass function of Angulo et al. (2012), for friends-of-friends masses."""

    mass_def: MassDef = eqx.field(static=True, default=MassDefFof, converter=_mass_def, kw_only=True)

    def _get_fsigma(self, cosmo, sigma, a, ln_m=None):
        return 0.201 * ((2.08 / sigma) ** 1.7 + 1.0) * jnp.exp(-1.172 / sigma**2)

    def _check_mass_def_strict(self, mass_def):  # CCL's
        return mass_def.delta != "fof"


class MassFuncJenkins01(MassFunc):
    r"""The mass function of Jenkins et al. (2001), for friends-of-friends masses."""

    mass_def: MassDef = eqx.field(static=True, default=MassDefFof, converter=_mass_def, kw_only=True)

    def _get_fsigma(self, cosmo, sigma, a, ln_m=None):
        return 0.315 * jnp.exp(-jnp.abs(0.61 - jnp.log(sigma)) ** 3.8)

    def _check_mass_def_strict(self, mass_def):  # CCL's
        return mass_def.delta != "fof"


