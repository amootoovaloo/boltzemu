"""The halo model (CCL's halos): mass definitions, mass functions, halo bias, concentration, the NFW profile,
and the halo-model power spectrum, trispectrum and super-sample response.

    hmc = bp.halos.HMCalculator(mass_function=bp.halos.MassFuncTinker08(mass_def="200m"),
                                halo_bias=bp.halos.HaloBiasTinker10(mass_def="200m"), mass_def="200m")
    nfw = bp.halos.HaloProfileNFW(mass_def="200m", concentration=bp.halos.ConcentrationDuffy08(mass_def="200m"))
    pk = bp.halos.halomod_power_spectrum(cosmo, hmc, k, a, nfw)
    tk = bp.halos.halomod_Tk3D_1h(cosmo, hmc, nfw)                   # for bp.angular_cl_cov_cNG(..., t_of_kk_a=tk)
    hod = bp.halos.HaloProfileHOD(mass_def="200m", concentration=bp.halos.ConcentrationDuffy08(mass_def="200m"))
    p_gg = bp.halos.halomod_Pk2D(cosmo, hmc, hod)                     # for bp.angular_cl(..., p_of_k_a=p_gg)

Galaxies (HaloProfileHOD) pair with themselves through their variance <N_g (N_g - 1)> u^2 by default, which CCL
gives only with prof_2pt=Profile2ptHOD() (its default is the plain product u^2); prof_2pt, prof12_2pt and
prof34_2pt take Profile2pt or Profile2ptHOD, as in CCL.

Mass definitions are MassDef objects or their names ("200m", "200c", "500c", "vir"), as in CCL.

Units and conventions are CCL's: masses in M_sun (not M_sun/h), k in 1/Mpc, comoving distances in Mpc.
The mass function is dn/dlog10 M (1/Mpc^3),

    dn/dlog10 M = f(sigma) rho_m / M |d ln sigma / d log10 M|,

with sigma(M) of the linear spectrum at the Lagrangian radius R = (3 M / 4 pi rho_m)^(1/3) and rho_m the
comoving matter density today. Integrals over mass run over log10 M on HALO_N_M points from HALO_LOG10_M_MIN
to HALO_LOG10_M_MAX (Simpson's rule, scipy's even-point form, as CCL), plus CCL's low-mass correction: the
mass (and mass-weighted bias) the grid misses is assigned to halos at the lowest mass, so that
int n M = rho_m and int n b M = rho_m.

Matter: the spectrum of cosmo.matter, as everywhere in boltzemu: "cb" (the default; cold dark matter and
baryons, the matter that falls into halos) or "total" (all matter, CCL's choice). rho_m and Omega_m(a) are
those of the same matter. Without massive neutrinos the two agree, and so do boltzemu and CCL.

Everything is JAX on fixed grids, so jit and grad apply to the cosmological parameters.
"""

from typing import Callable, Union

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import erf, gammainc, gammaln, sici

from boltzemu.constants import (
    DELTA_C_EDS,
    EINASTO_GAUSS_NODES,
    EINASTO_N_Q,
    EINASTO_Q_MAX,
    EINASTO_Q_MIN,
    HALO_LOG10_M_MAX,
    HALO_LOG10_M_MIN,
    HALO_N_M,
    RHO_CRITICAL_H2,
    TK3D_A_MIN,
    TK3D_K_MAX,
    TK3D_K_MIN,
    TK3D_N_A,
    TK3D_N_K,
)
from boltzemu.observables import correlations, covariances, power

# ------------------------------------------------------------------------------------------------------------
# densities of the halos' matter


def _omega_m0(cosmo):
    """Omega_m today of cosmo.matter: cold dark matter and baryons, plus the massive neutrinos for "total"."""
    if cosmo.matter == "total" and cosmo.n_massive_nu:
        return cosmo.omega_m + cosmo.expansion.omega_nu(1.0)
    return cosmo.omega_m


def rho_m(cosmo):
    """Comoving matter density today, M_sun / Mpc^3."""
    return RHO_CRITICAL_H2 * cosmo.h**2 * _omega_m0(cosmo)


def omega_m_of_a(cosmo, a):
    """Omega_m(a) of cosmo.matter."""
    if cosmo.matter == "total" and cosmo.n_massive_nu:
        return cosmo.expansion.omega_matter_of_a(a)
    return cosmo.expansion.omega_cb_of_a(a)


# ------------------------------------------------------------------------------------------------------------
# mass definitions


class MassDef(eqx.Module):
    """A spherical-overdensity mass definition: Delta times the critical or matter density ("critical" or
    "matter"), or Delta = "vir" (Bryan & Norman 1998); or friends-of-friends masses (Delta = "fof"), which
    have no overdensity and serve only to label mass functions fitted to them."""

    delta: Union[float, str] = eqx.field(static=True)
    rho_type: str = eqx.field(static=True)

    def __check_init__(self):
        if self.rho_type not in ("critical", "matter"):
            raise ValueError("rho_type must be 'critical' or 'matter'")
        if isinstance(self.delta, str) and self.delta not in ("vir", "fof"):
            raise ValueError("delta must be a number, 'vir' or 'fof'")

    @property
    def name(self):
        return self.delta if isinstance(self.delta, str) else f"{int(self.delta)}{self.rho_type[0]}"

    def get_delta_vir(self, cosmo, a):
        """Bryan & Norman's (1998) virial overdensity, with respect to this definition's density."""
        om = omega_m_of_a(cosmo, a)
        x = om - 1
        delta = 18 * np.pi**2 + 82 * x - 39 * x**2
        return delta / om if self.rho_type == "matter" else delta

    def get_delta(self, cosmo, a):
        """Delta with respect to this definition's density."""
        if self.delta == "fof":
            raise ValueError("friends-of-friends masses have no overdensity")
        if self.delta == "vir":
            return self.get_delta_vir(cosmo, a)
        return self.delta

    def delta_m(self, cosmo, a):
        """Delta with respect to the matter density at a."""
        delta = self.get_delta(cosmo, a)
        return delta if self.rho_type == "matter" else delta / omega_m_of_a(cosmo, a)

    def density(self, cosmo, a):
        """The reference density at a (physical, M_sun / Mpc^3)."""
        if self.rho_type == "critical":
            return RHO_CRITICAL_H2 * cosmo.h**2 * cosmo.expansion.hubble_ratio(a) ** 2
        return rho_m(cosmo) * a**-3

    def get_radius(self, cosmo, m, a):
        """The physical radius (Mpc) enclosing mass m (M_sun) at a."""
        return (jnp.asarray(m) / (4 / 3 * np.pi * self.get_delta(cosmo, a) * self.density(cosmo, a))) ** (1 / 3)

    def get_mass(self, cosmo, r, a):
        """The mass (M_sun) within physical radius r (Mpc) at a."""
        return 4 / 3 * np.pi * self.get_delta(cosmo, a) * self.density(cosmo, a) * jnp.asarray(r) ** 3


MassDef200m = MassDef(200.0, "matter")
MassDef200c = MassDef(200.0, "critical")
MassDef500c = MassDef(500.0, "critical")
MassDefVir = MassDef("vir", "critical")
MassDefFof = MassDef("fof", "matter")


def _mass_def(value):
    """A MassDef from itself or a name ("200m", "200c", "500c", "vir")."""
    if isinstance(value, MassDef):
        return value
    names = {"200m": MassDef200m, "200c": MassDef200c, "500c": MassDef500c, "vir": MassDefVir, "fof": MassDefFof}
    if value not in names:
        raise ValueError(f"unknown mass definition {value!r}; use one of {tuple(names)} or a MassDef")
    return names[value]


# ------------------------------------------------------------------------------------------------------------
# sigma(M)


def lagrangian_radius(cosmo, m):
    """R = (3 m / 4 pi rho_m)^(1/3), comoving Mpc."""
    return (3 * jnp.asarray(m) / (4 * np.pi * rho_m(cosmo))) ** (1 / 3)


def sigma_m(cosmo, m, a):
    """sigma(M, a) of the linear spectrum of cosmo.matter, for an array of masses at one scale factor."""
    return power.sigma_r(cosmo, lagrangian_radius(cosmo, m), a)[0]


def _sigma_and_slope(cosmo, m, a):
    """sigma(M) and d ln sigma / d log10 M (negative), for an array of masses at one scale factor."""
    ln_m = jnp.log(jnp.asarray(m, dtype=float))
    ln_sigma, slope = jax.jvp(lambda x: jnp.log(sigma_m(cosmo, jnp.exp(x), a)), (ln_m,), (jnp.ones_like(ln_m),))
    return jnp.exp(ln_sigma), slope * np.log(10.0)


# ------------------------------------------------------------------------------------------------------------
# mass functions


class _MassFunction(eqx.Module):
    """dn/dlog10 M (1/Mpc^3) from a multiplicity function f(sigma); subclasses define fsigma."""

    def fsigma(self, cosmo, sigma, a, ln_m):
        raise NotImplementedError

    def __call__(self, cosmo, m, a):
        sigma, slope = _sigma_and_slope(cosmo, m, a)
        ln_m = jnp.log(jnp.asarray(m, dtype=float))
        return self.fsigma(cosmo, sigma, a, ln_m) * rho_m(cosmo) * -slope / jnp.asarray(m)


_TINKER_DELTA = np.log10([200.0, 300.0, 400.0, 600.0, 800.0, 1200.0, 1600.0, 2400.0, 3200.0])


def _tinker(table, log_delta):
    return jnp.interp(log_delta, _TINKER_DELTA, jnp.asarray(table))


class MassFuncTinker08(_MassFunction):
    """Tinker et al. (2008), for spherical-overdensity masses."""

    mass_def: MassDef = eqx.field(static=True, default=MassDef200m, converter=_mass_def)

    def fsigma(self, cosmo, sigma, a, ln_m=None):
        ld = jnp.log10(self.mass_def.delta_m(cosmo, a))
        big_a = _tinker([0.186, 0.2, 0.212, 0.218, 0.248, 0.255, 0.26, 0.26, 0.26], ld) * a**0.14
        small_a = _tinker([1.47, 1.52, 1.56, 1.61, 1.87, 2.13, 2.3, 2.53, 2.66], ld) * a**0.06
        d = 10.0 ** (-((0.75 / (ld - np.log10(75.0))) ** 1.2))
        b = _tinker([2.57, 2.25, 2.05, 1.87, 1.59, 1.51, 1.46, 1.44, 1.41], ld) * a**d
        c = _tinker([1.19, 1.27, 1.34, 1.45, 1.58, 1.8, 1.97, 2.24, 2.44], ld)
        return big_a * ((b / sigma) ** small_a + 1) * jnp.exp(-c / sigma**2)


class MassFuncTinker10(_MassFunction):
    """Tinker et al. (2010), for spherical-overdensity masses; norm_all_z normalises at every redshift."""

    mass_def: MassDef = eqx.field(static=True, default=MassDef200m, converter=_mass_def)
    norm_all_z: bool = eqx.field(static=True, default=False)

    def fsigma(self, cosmo, sigma, a, ln_m=None):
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


def _delta_c(cosmo, a, fit):
    """Collapse threshold: Einstein-de Sitter, or Nakamura & Suto (1997) if fit."""
    if not fit:
        return DELTA_C_EDS
    return DELTA_C_EDS * (1 + 0.012299 * jnp.log10(omega_m_of_a(cosmo, a)))


class MassFuncSheth99(_MassFunction):
    """Sheth & Tormen (1999); use_delta_c_fit takes the threshold of Nakamura & Suto (1997)."""

    mass_def: MassDef = eqx.field(static=True, default=MassDef200m, converter=_mass_def)
    use_delta_c_fit: bool = eqx.field(static=True, default=False)

    def fsigma(self, cosmo, sigma, a, ln_m=None):
        nu = _delta_c(cosmo, a, self.use_delta_c_fit) / sigma
        return nu * 0.21615998645 * (1 + (0.707 * nu**2) ** -0.3) * jnp.exp(-0.707 * nu**2 / 2)


class MassFuncPress74(_MassFunction):
    """Press & Schechter (1974)."""

    mass_def: MassDef = eqx.field(static=True, default=MassDef200m, converter=_mass_def)

    def fsigma(self, cosmo, sigma, a, ln_m=None):
        nu = DELTA_C_EDS / sigma
        return np.sqrt(2 / np.pi) * nu * jnp.exp(-0.5 * nu**2)


class MassFuncWatson13(_MassFunction):
    """Watson et al. (2013): friends-of-friends (mass_def "fof") or spherical overdensity."""

    mass_def: MassDef = eqx.field(static=True, default=MassDef200m, converter=_mass_def)

    def fsigma(self, cosmo, sigma, a, ln_m=None):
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


_DESPALI_16 = {True: (0.3953, -0.1768, 0.7057, 0.2125, 0.3268, 0.2206, 0.1937, -0.0457),
               False: (0.3292, -0.1362, 0.7665, 0.2263, 0.4332, 0.2488, 0.2554, -0.1151)}


class MassFuncDespali16(_MassFunction):
    """Despali et al. (2016), for any overdensity; ellipsoidal: their fit with ellipsoidal halo finding."""

    mass_def: MassDef = eqx.field(static=True, default=MassDef200m, converter=_mass_def)
    ellipsoidal: bool = eqx.field(static=True, default=False)

    def fsigma(self, cosmo, sigma, a, ln_m=None):
        a0, a1, b0, b1, b2, p0, p1, p2 = _DESPALI_16[self.ellipsoidal]
        x = jnp.log10(self.mass_def.get_delta(cosmo, a) / self.mass_def.get_delta_vir(cosmo, a))
        big_a, small_a, p = a0 + a1 * x, b0 + b1 * x + b2 * x**2, p0 + p1 * x + p2 * x**2
        nu_p = small_a * (_delta_c(cosmo, a, True) / sigma) ** 2
        return 2.0 * big_a * jnp.sqrt(nu_p / 2.0 / np.pi) * jnp.exp(-0.5 * nu_p) * (1.0 + nu_p ** (-p))


_BOCQUET_16 = {(True, "200m"): (0.228, 2.15, 1.69, 1.3, 0.285, -0.058, -0.366, -0.045),
               (False, "200m"): (0.175, 1.53, 2.55, 1.19, -0.012, -0.04, -0.194, -0.021),
               (True, "200c"): (0.202, 2.21, 2.0, 1.57, 1.147, 0.375, -1.074, -0.196),
               (False, "200c"): (0.222, 1.71, 2.24, 1.46, 0.269, 0.321, -0.621, -0.153),
               (True, "500c"): (0.18, 2.29, 2.44, 1.97, 1.088, 0.15, -1.008, -0.322),
               (False, "500c"): (0.241, 2.18, 2.35, 2.02, 0.37, 0.251, -0.698, -0.31)}


class MassFuncBocquet16(_MassFunction):
    """Bocquet et al. (2016), for 200m, 200c or 500c masses; hydro: their hydrodynamical simulations."""

    mass_def: MassDef = eqx.field(static=True, default=MassDef200m, converter=_mass_def)
    hydro: bool = eqx.field(static=True, default=True)

    def __check_init__(self):
        if self.mass_def.name not in ("200m", "200c", "500c"):
            raise ValueError("Bocquet et al. (2016) is defined for 200m, 200c and 500c masses only")

    def fsigma(self, cosmo, sigma, a, ln_m=None):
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


# ------------------------------------------------------------------------------------------------------------
# halo bias


class _HaloBias(eqx.Module):
    """Linear halo bias b(M); subclasses define bsigma."""

    def bsigma(self, cosmo, sigma, a):
        raise NotImplementedError

    def __call__(self, cosmo, m, a):
        return self.bsigma(cosmo, sigma_m(cosmo, m, a), a)


class HaloBiasTinker10(_HaloBias):
    """Tinker et al. (2010)."""

    mass_def: MassDef = eqx.field(static=True, default=MassDef200m, converter=_mass_def)

    def bsigma(self, cosmo, sigma, a):
        nu = DELTA_C_EDS / sigma
        ld = jnp.log10(self.mass_def.delta_m(cosmo, a))
        xp = jnp.exp(-((4.0 / ld) ** 4.0))
        big_a = 1.0 + 0.24 * ld * xp
        big_c = 0.019 + 0.107 * ld + 0.19 * xp
        small_a = 0.44 * ld - 0.88
        nupa = nu**small_a
        return 1 - big_a * nupa / (nupa + DELTA_C_EDS**small_a) + 0.183 * nu**1.5 + big_c * nu**2.4


class HaloBiasSheth99(_HaloBias):
    """Sheth & Tormen (1999)."""

    mass_def: MassDef = eqx.field(static=True, default=MassDef200m, converter=_mass_def)
    use_delta_c_fit: bool = eqx.field(static=True, default=False)

    def bsigma(self, cosmo, sigma, a):
        delta_c = _delta_c(cosmo, a, self.use_delta_c_fit)
        anu2 = 0.707 * (delta_c / sigma) ** 2
        return 1 + (anu2 - 1 + 2 * 0.3 / (1 + anu2**0.3)) / delta_c


# ------------------------------------------------------------------------------------------------------------
# concentration and profile

_DUFFY_08 = {"vir": (7.85, -0.081, -0.71), "200m": (10.14, -0.081, -1.01), "200c": (5.71, -0.084, -0.47)}


class ConcentrationDuffy08(eqx.Module):
    """c(M) = fc_bar A (M h / 2 10^12 M_sun)^B a^-C of Duffy et al. (2008), for "vir", "200m" or "200c"."""

    mass_def: MassDef = eqx.field(static=True, default=MassDef200c, converter=_mass_def)
    fc_bar: float = 1.0

    def __check_init__(self):
        if self.mass_def.name not in _DUFFY_08:
            raise ValueError(f"Duffy et al. (2008) is defined for {tuple(_DUFFY_08)} masses only")

    def __call__(self, cosmo, m, a):
        big_a, big_b, big_c = _DUFFY_08[self.mass_def.name]
        return self.fc_bar * big_a * (jnp.asarray(m) * cosmo.h * 5e-13) ** big_b * a ** (-big_c)


class _MatterProfile(eqx.Module):
    """A matter profile: fourier(cosmo, k, m, a) in M_sun, shape (n_m, n_k), normalised by rho_m."""

    is_number_counts = False

    def get_normalization(self, cosmo, a, hmc=None):
        """The matter density that turns the profile into a density contrast (CCL's normalisation)."""
        return rho_m(cosmo)

    def _scale(self, cosmo, m, a):
        """(m, comoving halo radius, concentration, scale radius) as arrays."""
        m = jnp.atleast_1d(jnp.asarray(m, dtype=float))
        radius = self.mass_def.get_radius(cosmo, m, a) / a
        c = self.concentration(cosmo, m, a)
        return m, radius, c, radius / c


class HaloProfileNFW(_MatterProfile):
    """The Navarro-Frenk-White matter profile; truncated at the halo radius (the default, as CCL) or not.
    fourier(cosmo, k, m, a) is its Fourier transform in M_sun (analytic, with Si and Ci), shape (n_m, n_k)."""

    mass_def: MassDef = eqx.field(static=True, converter=_mass_def)
    concentration: Callable = eqx.field(static=True)
    truncated: bool = eqx.field(static=True, default=True)

    def fourier(self, cosmo, k, m, a):
        m = jnp.atleast_1d(jnp.asarray(m, dtype=float))
        k = jnp.atleast_1d(jnp.asarray(k, dtype=float))
        radius = self.mass_def.get_radius(cosmo, m, a) / a                     # comoving
        c = self.concentration(cosmo, m, a)
        x = k[None, :] * (radius / c)[:, None]
        si2, ci2 = sici(x)
        p1 = m / (jnp.log(1 + c) - c / (1 + c))
        if self.truncated:
            si1, ci1 = sici((1 + c[:, None]) * x)
            p2 = jnp.sin(x) * (si1 - si2) + jnp.cos(x) * (ci1 - ci2)
            p3 = jnp.sin(c[:, None] * x) / ((1 + c[:, None]) * x)
            return p1[:, None] * (p2 - p3)
        return p1[:, None] * (jnp.sin(x) * (0.5 * np.pi - si2) - jnp.cos(x) * ci2)


class HaloProfileHernquist(_MatterProfile):
    """The Hernquist (1990) profile, rho = rho_s / (x (1 + x)^3), truncated at the halo radius (the default, as
    CCL) or not; its Fourier transform is analytic (with Si and Ci)."""

    mass_def: MassDef = eqx.field(static=True, converter=_mass_def)
    concentration: Callable = eqx.field(static=True)
    truncated: bool = eqx.field(static=True, default=True)

    def fourier(self, cosmo, k, m, a):
        m, _, c, r_s = self._scale(cosmo, m, a)
        k = jnp.atleast_1d(jnp.asarray(k, dtype=float))
        x = k[None, :] * r_s[:, None]
        si2, ci2 = sici(x)
        p1 = m / ((c / (c + 1)) ** 2 / 2)
        if self.truncated:
            cp1 = c[:, None] + 1
            si1, ci1 = sici(cp1 * x)
            p2 = x * jnp.sin(x) * (ci1 - ci2) - x * jnp.cos(x) * (si1 - si2)
            p3 = -1 + jnp.sin(c[:, None] * x) / (cp1**2 * x) + cp1 * jnp.cos(c[:, None] * x) / cp1**2
            return p1[:, None] * (p2 - p3) / 2
        p2 = (-x * (2 * jnp.sin(x) * ci2 + np.pi * jnp.cos(x)) + 2 * x * jnp.cos(x) * si2 + 2) / 4
        return p1[:, None] * p2


_EINASTO_Q = np.logspace(np.log10(EINASTO_Q_MIN), np.log10(EINASTO_Q_MAX), EINASTO_N_Q)   # k r_s (untruncated)
_GAUSS_X, _GAUSS_W = np.polynomial.legendre.leggauss(EINASTO_GAUSS_NODES)


class HaloProfileEinasto(_MatterProfile):
    """The Einasto (1965) profile, rho = rho_s exp(-2 (x^alpha - 1) / alpha), x = r / r_s, normalised to M within
    the halo radius; untruncated (the default, as CCL) or truncated there. alpha a number, or "cosmo": the fit
    of Gao et al. (2008), alpha = 0.155 + 0.0095 nu^2 with nu of the virial mass. The Fourier transform is
    numerical: FFTLog in x (untruncated) or Gauss-Legendre quadrature over the halo (truncated)."""

    mass_def: MassDef = eqx.field(static=True, converter=_mass_def)
    concentration: Callable = eqx.field(static=True)
    truncated: bool = eqx.field(static=True, default=False)
    alpha: Union[float, str] = eqx.field(static=True, default="cosmo")

    def get_alpha(self, cosmo, m, a):
        m = jnp.atleast_1d(jnp.asarray(m, dtype=float))
        if self.alpha != "cosmo":
            return jnp.full_like(m, float(self.alpha))
        m_vir = mass_translator(mass_in=self.mass_def, mass_out=MassDef("vir", "matter"),
                                concentration=self.concentration)(cosmo, m, a)
        nu = 1.686 / sigma_m(cosmo, m_vir, a)
        return 0.155 + 0.0095 * nu**2

    def fourier(self, cosmo, k, m, a):
        m, _, c, r_s = self._scale(cosmo, m, a)
        k = jnp.atleast_1d(jnp.asarray(k, dtype=float))
        alpha = self.get_alpha(cosmo, m, a)
        s = 3 / alpha
        mass_within = (np.pi * 2 ** (2 - s) * alpha ** (s - 1) * jnp.exp(2 / alpha) * jnp.exp(gammaln(s))
                       * gammainc(s, 2 / alpha * c**alpha))                    # M / (rho_s r_s^3)
        q = k[None, :] * r_s[:, None]                                              # (n_m, n_k)
        if self.truncated:
            x = (jnp.asarray(_GAUSS_X)[None, :] + 1) / 2 * c[:, None]               # nodes on [0, c]
            w = jnp.asarray(_GAUSS_W)[None, :] * c[:, None] / 2
            shape = x**2 * jnp.exp(-2 * (x ** alpha[:, None] - 1) / alpha[:, None]) * w   # (n_m, n_nodes)
            transform = 4 * np.pi * jnp.einsum("mn,mkn->mk", shape, jnp.sinc(q[:, :, None] * x[:, None, :] / np.pi))
        else:
            grid = correlations.FFTLOG_GRID                                         # dimensionless x
            profile = jnp.exp(-2 * (grid[None, :] ** alpha[:, None] - 1) / alpha[:, None])
            table = (2 * np.pi) ** 3 * correlations.hankel(profile, jnp.asarray(_EINASTO_Q), 0)      # (n_m, n_q)
            transform = jax.vmap(lambda row, qq: jnp.interp(jnp.log(qq), jnp.log(jnp.asarray(_EINASTO_Q)), row))(
                table, q)
        return (m / mass_within)[:, None] * transform


class HaloProfileHOD(_MatterProfile):
    """Galaxies of a halo occupation distribution (Zheng et al. 2005, as CCL's HaloProfileHOD): centrals
    N_c = [1 + erf(ln(M / M_min) / sigma_lnM)] / 2 at the centre (a fraction fc of them), satellites
    N_s = ((M - M0) / M1)^alpha for M > M0 in an NFW profile with scale radius bg r_s, truncated at bmax R.
    Each parameter p evolves as p_0 + p_p (a - a_pivot); log10 masses in M_sun. ns_independent: satellites need
    no central. Normalised by the mean galaxy density n_g = int n(M) <N_g>(M), so fourier gives the galaxy
    count profile; the parameters are differentiable."""

    mass_def: MassDef = eqx.field(static=True, converter=_mass_def)
    concentration: Callable = eqx.field(static=True)
    log10Mmin_0: float = 12.0  # noqa: N815 (CCL's names)
    log10Mmin_p: float = 0.0  # noqa: N815
    siglnM_0: float = 0.4  # noqa: N815
    siglnM_p: float = 0.0  # noqa: N815
    log10M0_0: float = 7.0  # noqa: N815
    log10M0_p: float = 0.0  # noqa: N815
    log10M1_0: float = 13.3  # noqa: N815
    log10M1_p: float = 0.0  # noqa: N815
    alpha_0: float = 1.0
    alpha_p: float = 0.0
    fc_0: float = 1.0
    fc_p: float = 0.0
    bg_0: float = 1.0
    bg_p: float = 0.0
    bmax_0: float = 1.0
    bmax_p: float = 0.0
    a_pivot: float = 1.0
    ns_independent: bool = eqx.field(static=True, default=False)

    is_number_counts = True

    def _at(self, name, a):
        return getattr(self, name + "_0") + getattr(self, name + "_p") * (a - self.a_pivot)

    def n_centrals(self, m, a):
        return 0.5 * (1 + erf(jnp.log(m / 10.0 ** self._at("log10Mmin", a)) / self._at("siglnM", a)))

    def n_satellites(self, m, a):
        m0, m1 = 10.0 ** self._at("log10M0", a), 10.0 ** self._at("log10M1", a)
        return jnp.where(m >= m0, (jnp.abs(m - m0) / m1) ** self._at("alpha", a), 0.0)

    def _satellite_fourier(self, cosmo, k, m, a):
        """The satellites' normalised NFW profile, shape (n_m, n_k)."""
        m, _, c, r_s = self._scale(cosmo, m, a)
        k = jnp.atleast_1d(jnp.asarray(k, dtype=float))
        bg, bmax = self._at("bg", a), self._at("bmax", a)
        c = c * bmax / bg
        x = k[None, :] * (r_s * bg)[:, None]
        si1, ci1 = sici((1 + c[:, None]) * x)
        si2, ci2 = sici(x)
        p2 = jnp.sin(x) * (si1 - si2) + jnp.cos(x) * (ci1 - ci2)
        p3 = jnp.sin(c[:, None] * x) / ((1 + c[:, None]) * x)
        return (p2 - p3) / _nfw_mass(c)[:, None]

    def _occupation(self, m, a):
        m = jnp.atleast_1d(jnp.asarray(m, dtype=float))
        return self.n_centrals(m, a)[:, None], self.n_satellites(m, a)[:, None], self._at("fc", a)

    def fourier(self, cosmo, k, m, a):
        n_c, n_s, fc = self._occupation(m, a)
        u = self._satellite_fourier(cosmo, k, m, a)
        return n_c * fc + n_s * u if self.ns_independent else n_c * (fc + n_s * u)

    def fourier_variance(self, cosmo, k, m, a):
        """<N_g (N_g - 1)> u^2: the galaxy pairs of one halo (CCL's Profile2ptHOD), shape (n_m, n_k)."""
        n_c, n_s, fc = self._occupation(m, a)
        satellites = n_s * self._satellite_fourier(cosmo, k, m, a)
        if self.ns_independent:
            return 2 * n_c * fc * satellites + satellites**2
        return n_c * (2 * fc * satellites + satellites**2)

    def get_normalization(self, cosmo, a, hmc=None):
        """The mean galaxy density n_g (1/Mpc^3), from the mass function of hmc."""
        if hmc is None:
            raise ValueError("the HOD's normalisation, the mean galaxy density, needs a halo-model calculator (hmc)")

        def mean_number(m):
            n_c, n_s, fc = self.n_centrals(m, a), self.n_satellites(m, a), self._at("fc", a)
            return n_c * fc + n_s if self.ns_independent else n_c * (fc + n_s)

        return hmc.integrate_over_massfunc(mean_number, cosmo, a)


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
    """NFW concentration for overdensity delta_new of a halo with c_old at delta_old (both with respect to the
    same density): delta c^3 / m(c) is the same for both, m(c) = ln(1 + c) - c / (1 + c)."""
    c_old = jnp.asarray(c_old, dtype=float)
    target = Delta_old * c_old**3 / _nfw_mass(c_old) / Delta_new
    return _solve_increasing(lambda c: c**3 / _nfw_mass(c), target, np.log(1e-3), np.log(1e4))


def mass_translator(*, mass_in, mass_out, concentration):
    """A function (cosmo, m, a) -> the mass in mass_out of halos of mass m in mass_in, for NFW profiles with
    the given concentration (CCL's mass_translator)."""
    mass_in, mass_out = _mass_def(mass_in), _mass_def(mass_out)

    def overdensity(mass_def, cosmo, a):
        """Delta with respect to the critical density."""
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


class ConcentrationConstant(eqx.Module):
    """c(M) = c for every mass."""

    c: float = 1.0
    mass_def: MassDef = eqx.field(static=True, default=MassDef200c, converter=_mass_def)

    def __call__(self, cosmo, m, a):
        return jnp.full_like(jnp.asarray(m, dtype=float), self.c)


class ConcentrationKlypin11(eqx.Module):
    """c(M) = 9.6 (M h / 10^12 M_sun)^-0.075 of Klypin et al. (2011), for virial masses."""

    mass_def: MassDef = eqx.field(static=True, default=MassDefVir, converter=_mass_def)

    def __check_init__(self):
        if self.mass_def.name != "vir":
            raise ValueError("Klypin et al. (2011) is defined for virial masses only")

    def __call__(self, cosmo, m, a):
        return 9.6 * (jnp.asarray(m) * cosmo.h * 1e-12) ** -0.075


_BHATTACHARYA_13 = {"vir": (7.7, 0.9, -0.29), "200m": (9.0, 1.15, -0.29), "200c": (5.9, 0.54, -0.35)}


class ConcentrationBhattacharya13(eqx.Module):
    """c(M) = A D(a)^B nu^C of Bhattacharya et al. (2013), for "vir", "200m" or "200c" masses."""

    mass_def: MassDef = eqx.field(static=True, default=MassDef200c, converter=_mass_def)

    def __check_init__(self):
        if self.mass_def.name not in _BHATTACHARYA_13:
            raise ValueError(f"Bhattacharya et al. (2013) is defined for {tuple(_BHATTACHARYA_13)} masses only")

    def __call__(self, cosmo, m, a):
        big_a, big_b, big_c = _BHATTACHARYA_13[self.mass_def.name]
        nu = _delta_c(cosmo, a, True) / sigma_m(cosmo, m, a)
        return big_a * power.growth_factor(cosmo, a)[0] ** big_b * nu**big_c


class ConcentrationPrada12(eqx.Module):
    """Prada et al. (2012), for 200c masses."""

    mass_def: MassDef = eqx.field(static=True, default=MassDef200c, converter=_mass_def)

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


class ConcentrationDiemer15(eqx.Module):
    """Diemer & Kravtsov (2015), for 200c masses: from nu and the slope n of P_lin at k = 2 pi / R_L."""

    mass_def: MassDef = eqx.field(static=True, default=MassDef200c, converter=_mass_def)

    def __check_init__(self):
        if self.mass_def.name != "200c":
            raise ValueError("Diemer & Kravtsov (2015) is defined for 200c masses only")

    def __call__(self, cosmo, m, a):
        ln_k = jnp.log(2 * np.pi / lagrangian_radius(cosmo, m))
        _, n = jax.jvp(lambda x: jnp.log(power.linear_power(cosmo, jnp.exp(x), a)[0]), (ln_k,), (jnp.ones_like(ln_k),))
        nu = DELTA_C_EDS / sigma_m(cosmo, m, a)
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


class ConcentrationIshiyama21(eqx.Module):
    """Ishiyama et al. (2021), for "vir", "200c" or "500c" masses (500c not with Vmax); relaxed halos only, or
    the concentration from the maximum circular velocity (Vmax), as in CCL."""

    mass_def: MassDef = eqx.field(static=True, default=MassDef500c, converter=_mass_def)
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


class Profile2pt(eqx.Module):
    """The one-halo two-point profile <u1 u2> = (1 + r_corr) u1 u2 (CCL's Profile2pt): r_corr correlates the
    two profiles' scatter at fixed mass."""

    r_corr: float = 0.0

    def fourier_2pt(self, cosmo, k, m, a, prof, prof2=None):
        u1 = prof.fourier(cosmo, k, m, a)
        u2 = u1 if prof2 is None or prof2 is prof else prof2.fourier(cosmo, k, m, a)
        return (1 + self.r_corr) * u1 * u2


class Profile2ptHOD(Profile2pt):
    """<N_g (N_g - 1)> u^2 of a galaxy profile with itself, without central-central self-pairs (CCL's
    Profile2ptHOD); for two different profiles, the plain product."""

    def fourier_2pt(self, cosmo, k, m, a, prof, prof2=None):
        if prof2 is None or prof2 is prof:
            return prof.fourier_variance(cosmo, k, m, a)
        return super().fourier_2pt(cosmo, k, m, a, prof, prof2)


# ------------------------------------------------------------------------------------------------------------
# integrals over the mass function


def _simpson_weights(n, step):
    """Weights of scipy.integrate.simpson on n uniform points (for even n, Simpson on the first n - 1 points
    and the correction of the last interval scipy uses)."""
    w = np.zeros(n)
    odd = n if n % 2 else n - 1
    w[:odd] += np.r_[1, np.tile([4, 2], (odd - 3) // 2), 4, 1] * step / 3 if odd >= 3 else 0
    if n % 2 == 0:
        w[-1] += 5 * step / 12
        w[-2] += 2 * step / 3
        w[-3] -= step / 12
    return w


class HMCalculator(eqx.Module):
    """Integrals of halo properties over the mass function, as CCL's HMCalculator (Simpson's rule in log10 M,
    plus the low-mass correction of the module docstring)."""

    mass_function: Callable = eqx.field(static=True)
    halo_bias: Callable = eqx.field(static=True)
    mass_def: MassDef = eqx.field(static=True, default=MassDef200m, converter=_mass_def)
    log10M_min: float = eqx.field(static=True, default=HALO_LOG10_M_MIN)  # noqa: N815 (CCL's name)
    log10M_max: float = eqx.field(static=True, default=HALO_LOG10_M_MAX)  # noqa: N815 (CCL's name)
    nM: int = eqx.field(static=True, default=HALO_N_M)  # noqa: N815 (CCL's name)

    @property
    def log10_mass(self):
        return np.linspace(self.log10M_min, self.log10M_max, self.nM)

    @property
    def mass(self):
        return 10.0 ** self.log10_mass

    def _weights(self):
        return jnp.asarray(_simpson_weights(self.nM, (self.log10M_max - self.log10M_min) / (self.nM - 1)))

    def ingredients(self, cosmo, a):
        """(n(M), its low-mass correction, b(M), its correction) at one scale factor."""
        m, w, rho = jnp.asarray(self.mass), self._weights(), rho_m(cosmo)
        mf = self.mass_function(cosmo, m, a)
        mf0 = (rho - jnp.sum(w * mf * m)) / m[0]
        bf = self.halo_bias(cosmo, m, a)
        mbf0 = (rho - jnp.sum(w * mf * bf * m)) / m[0]
        return mf, mf0, bf, mbf0

    def _over_mf(self, values, mf, mf0):
        """int dlog10 M n(M) values(M) + mf0 values(M_min); M on the last axis."""
        return jnp.sum(self._weights() * mf * values, axis=-1) + mf0 * values[..., 0]

    def integrate_over_massfunc(self, func, cosmo, a):
        """int dlog10 M n(M) func(M)."""
        mf, mf0, _, _ = self.ingredients(cosmo, a)
        return self._over_mf(func(jnp.asarray(self.mass)), mf, mf0)

    def I_0_1(self, cosmo, k, a, prof):  # noqa: N802 (CCL's names)
        """int n(M) u(k|M) dlog10 M."""
        mf, mf0, _, _ = self.ingredients(cosmo, a)
        return self._over_mf(prof.fourier(cosmo, k, self.mass, a).T, mf, mf0)

    def I_1_1(self, cosmo, k, a, prof):  # noqa: N802
        """int n(M) b(M) u(k|M) dlog10 M."""
        mf, _, bf, mbf0 = self.ingredients(cosmo, a)
        return self._over_mf(prof.fourier(cosmo, k, self.mass, a).T, mf * bf, mbf0)

    def I_0_2(self, cosmo, k, a, prof, prof2=None, prof_2pt=None):  # noqa: N802
        """int n(M) <u1 u2>(k|M) dlog10 M (prof_2pt: see Profile2pt)."""
        mf, mf0, _, _ = self.ingredients(cosmo, a)
        return self._over_mf(self._product(cosmo, k, a, prof, prof2, prof_2pt), mf, mf0)

    def I_1_2(self, cosmo, k, a, prof, prof2=None, prof_2pt=None):  # noqa: N802
        """int n(M) b(M) <u1 u2>(k|M) dlog10 M."""
        mf, _, bf, mbf0 = self.ingredients(cosmo, a)
        return self._over_mf(self._product(cosmo, k, a, prof, prof2, prof_2pt), mf * bf, mbf0)

    def I_0_22(self, cosmo, k, a, prof, prof2=None, prof3=None, prof4=None, prof12_2pt=None,  # noqa: N802
               prof34_2pt=None):
        """int n(M) <u1 u2>(k1|M) <u3 u4>(k2|M) dlog10 M, shape (n_k2, n_k1) as CCL."""
        mf, mf0, _, _ = self.ingredients(cosmo, a)
        prof3 = prof if prof3 is None else prof3
        u12 = self._product(cosmo, k, a, prof, prof2, prof12_2pt)              # (n_k, n_M)
        u34 = self._product(cosmo, k, a, prof3, prof4 if prof4 is not None else prof2,
                            prof12_2pt if prof34_2pt is None else prof34_2pt)
        return self._over_mf(u12[None, :, :] * u34[:, None, :], mf, mf0)

    def _product(self, cosmo, k, a, prof, prof2, prof_2pt=None):
        """<u1 u2>(k|M), shape (n_k, n_M): prof_2pt's, or by default the HOD's variance for a galaxy profile with
        itself and the plain product otherwise."""
        prof2 = prof if prof2 is None else prof2
        if prof_2pt is None:
            prof_2pt = Profile2ptHOD() if prof2 is prof and hasattr(prof, "fourier_variance") else Profile2pt()
        return prof_2pt.fourier_2pt(cosmo, k, self.mass, a, prof, prof2).T


# ------------------------------------------------------------------------------------------------------------
# power spectrum, trispectrum and super-sample response


def _linear(cosmo, k, a):
    return cosmo.linear_power(k, 1 / a - 1)[0]


def _spectrum(p_of_k_a):
    """The 2-halo spectrum as a function of (cosmo, k, a): linear by default, or (cosmo, k, z) -> P."""
    if p_of_k_a is None:
        return _linear
    return lambda cosmo, k, a: p_of_k_a(cosmo, k, jnp.atleast_1d(1 / a - 1))[0]


def _each_a(function, a):
    """function(a) for a number, or for each a of an array (stacked along a first axis). Compiled once and run
    as a loop (jax.lax.map), which keeps the memory of one scale factor at a time."""
    if np.ndim(a) == 0:
        return jax.jit(function)(jnp.asarray(a, dtype=float))
    return jax.jit(lambda values: jax.lax.map(function, values))(jnp.asarray(a, dtype=float))


def halomod_power_spectrum(cosmo, hmc, k, a, prof, *, prof2=None, prof_2pt=None, p_of_k_a=None, get_1h=True,
                           get_2h=True, smooth_transition=None, suppress_1h=None):
    """P(k, a) of the halo model: [I_1_1(prof) I_1_1(prof2) P_lin + I_0_2] / (rho1 rho2). smooth_transition
    (alpha(a)) and suppress_1h (k_star(a)) are CCL's options. Shape (n_a, n_k), or (n_k,) for a number a."""
    k = jnp.atleast_1d(jnp.asarray(k, dtype=float))
    prof2 = prof if prof2 is None else prof2
    spectrum = _spectrum(p_of_k_a)

    def one(a):
        norm = prof.get_normalization(cosmo, a, hmc) * prof2.get_normalization(cosmo, a, hmc)
        two_halo = 0.0
        if get_2h:
            i11 = hmc.I_1_1(cosmo, k, a, prof)
            i11_2 = i11 if prof2 is prof else hmc.I_1_1(cosmo, k, a, prof2)
            two_halo = spectrum(cosmo, k, a) * i11 * i11_2
        one_halo = 0.0
        if get_1h:
            one_halo = hmc.I_0_2(cosmo, k, a, prof, prof2, prof_2pt)
            if suppress_1h is not None:
                k_star = suppress_1h(a)
                one_halo = one_halo * (k / k_star) ** 4 / (1 + (k / k_star) ** 4)
        if smooth_transition is None:
            return (one_halo + two_halo) / norm
        alpha = smooth_transition(a)
        return (one_halo**alpha + two_halo**alpha) ** (1 / alpha) / norm

    return _each_a(one, a)


def halomod_trispectrum_1h(cosmo, hmc, k, a, prof, *, prof2=None, prof3=None, prof4=None, prof12_2pt=None,
                           prof34_2pt=None):
    """The 1-halo trispectrum T(k1, k2) = I_0_22 / (rho1 rho2 rho3 rho4): shape (n_a, n_k, n_k)."""
    k = jnp.atleast_1d(jnp.asarray(k, dtype=float))
    prof2 = prof if prof2 is None else prof2
    prof3 = prof if prof3 is None else prof3
    prof4 = prof2 if prof4 is None else prof4

    def one(a):
        norm = 1.0
        for p in (prof, prof2, prof3, prof4):
            norm = norm * p.get_normalization(cosmo, a, hmc)
        return hmc.I_0_22(cosmo, k, a, prof, prof2, prof3, prof4, prof12_2pt, prof34_2pt) / norm

    return _each_a(one, a)


def halomod_ssc_response(cosmo, hmc, k, a, prof, *, prof2=None, prof_2pt=None, p_of_k_a=None):
    """dP/d delta_b of the halo model (super-sample response), [(47/21 - (1/3) dlnP/dlnk) I_1_1 I_1_1 P + I_1_2]
    / (rho1 rho2): shape (n_a, n_k). For number-count profiles (the HOD), CCL's counterterm -(b1 + b2) P, with
    b the profile's large-scale bias I_1_1 / n, accounts for the response of the mean number density."""
    k = jnp.atleast_1d(jnp.asarray(k, dtype=float))
    prof2 = prof if prof2 is None else prof2
    spectrum = _spectrum(p_of_k_a)

    def one(a):
        norm = prof.get_normalization(cosmo, a, hmc) * prof2.get_normalization(cosmo, a, hmc)
        i11 = hmc.I_1_1(cosmo, k, a, prof)
        i11_2 = i11 if prof2 == prof else hmc.I_1_1(cosmo, k, a, prof2)
        ln_k = jnp.log(k)
        ln_p, slope = jax.jvp(lambda x: jnp.log(spectrum(cosmo, jnp.exp(x), a)), (ln_k,), (jnp.ones_like(ln_k),))
        p = jnp.exp(ln_p)
        response = ((47 / 21 - slope / 3) * i11 * i11_2 * p + hmc.I_1_2(cosmo, k, a, prof, prof2, prof_2pt)) / norm
        if prof.is_number_counts or prof2.is_number_counts:
            n1, n2 = prof.get_normalization(cosmo, a, hmc), prof2.get_normalization(cosmo, a, hmc)
            b1 = i11 / n1 if prof.is_number_counts else 0.0
            b2 = i11_2 / n2 if prof2.is_number_counts else 0.0
            spectrum_12 = (p * i11 * i11_2 + hmc.I_0_2(cosmo, k, a, prof, prof2, prof_2pt)) / (n1 * n2)
            response = response - (b1 + b2) * spectrum_12
        return response

    return _each_a(one, a)


def _tk3d_grids(lk_arr, a_arr):
    """Default grids of the Tk3D tables (constants.TK3D_*: 64 scale factors 0.1 <= a <= 1, 160 wavenumbers
    1e-4 <= k <= 1e2 1/Mpc; covariances within 0.5% of CCL's with finer grids)."""
    a = np.linspace(TK3D_A_MIN, 1.0, TK3D_N_A) if a_arr is None else np.sort(np.asarray(a_arr, dtype=float))
    if lk_arr is None:
        return a, np.log(np.logspace(np.log10(TK3D_K_MIN), np.log10(TK3D_K_MAX), TK3D_N_K))
    return a, np.asarray(lk_arr, dtype=float)


def halomod_Tk3D_1h(cosmo, hmc, prof, *, prof2=None, prof3=None, prof4=None, prof12_2pt=None,  # noqa: N802
                    prof34_2pt=None, lk_arr=None, a_arr=None):
    """The 1-halo trispectrum as a Tk3D (for covariances.angular_cl_cov_cNG), interpolated in ln T."""
    a, ln_k = _tk3d_grids(lk_arr, a_arr)
    table = halomod_trispectrum_1h(cosmo, hmc, np.exp(ln_k), a, prof, prof2=prof2, prof3=prof3, prof4=prof4,
                                   prof12_2pt=prof12_2pt, prof34_2pt=prof34_2pt)
    return covariances.Tk3D(a=jnp.asarray(a), ln_k=jnp.asarray(ln_k), table=jnp.log(jnp.swapaxes(table, 1, 2)),
                            is_log=True)


def halomod_Tk3D_SSC(cosmo, hmc, prof, *, prof2=None, prof3=None, prof4=None, prof12_2pt=None,  # noqa: N802
                     prof34_2pt=None, p_of_k_a=None, lk_arr=None, a_arr=None):
    """The super-sample response product dP12/d delta_b dP34/d delta_b as a factorised Tk3D (for
    covariances.angular_cl_cov_SSC). Interpolated in ln (dP/d delta_b) for matter profiles, whose response is
    positive; linearly when a profile counts galaxies (with the counterterm the response changes sign)."""
    a, ln_k = _tk3d_grids(lk_arr, a_arr)
    k = np.exp(ln_k)
    response12 = halomod_ssc_response(cosmo, hmc, k, a, prof, prof2=prof2, prof_2pt=prof12_2pt, p_of_k_a=p_of_k_a)
    prof3 = prof if prof3 is None else prof3
    prof4 = (prof2 if prof2 is not None else prof3) if prof4 is None else prof4
    same = prof3 is prof and prof4 is (prof if prof2 is None else prof2)
    two34 = prof12_2pt if prof34_2pt is None else prof34_2pt
    response34 = response12 if same and prof34_2pt is None else halomod_ssc_response(
        cosmo, hmc, k, a, prof3, prof2=prof4, prof_2pt=two34, p_of_k_a=p_of_k_a)
    counts = any(p is not None and p.is_number_counts for p in (prof, prof2, prof3, prof4))
    if counts:
        return covariances.Tk3D(a=jnp.asarray(a), ln_k=jnp.asarray(ln_k), pk1=response12, pk2=response34)
    return covariances.Tk3D(a=jnp.asarray(a), ln_k=jnp.asarray(ln_k), pk1=jnp.log(response12),
                            pk2=jnp.log(response34), is_log=True)



class HaloModelPk2D(eqx.Module):
    """A halo-model P(k, a) tabulated on (a, ln k) and interpolated (linearly in ln P, a and ln k): a function
    (cosmo, k, z) -> P(k, z) for angular_cl(..., power=) or p_of_k_a=. The table belongs to the cosmology it was
    computed for; the cosmo argument is ignored."""

    a: jax.Array
    ln_k: jax.Array
    ln_p: jax.Array

    def __call__(self, cosmo, k, z):
        z = jnp.atleast_1d(jnp.asarray(z, dtype=float))
        ln_k = jnp.log(jnp.asarray(k, dtype=float))
        at_a = jax.vmap(lambda column: jnp.interp(1 / (1 + z), self.a, column), in_axes=1, out_axes=1)(self.ln_p)
        values = jax.vmap(lambda row: jnp.interp(ln_k.ravel(), self.ln_k, row))(at_a)
        return jnp.exp(values).reshape(z.shape + ln_k.shape)


def halomod_Pk2D(cosmo, hmc, prof, *, prof2=None, prof_2pt=None, p_of_k_a=None, get_1h=True, get_2h=True,  # noqa: N802
                 lk_arr=None, a_arr=None, smooth_transition=None, suppress_1h=None):
    """The halo-model P(k, a) of halomod_power_spectrum as a HaloModelPk2D (CCL's halomod_Pk2D), on the grids of
    the Tk3D tables unless given."""
    a, ln_k = _tk3d_grids(lk_arr, a_arr)
    p = halomod_power_spectrum(cosmo, hmc, np.exp(ln_k), a, prof, prof2=prof2, prof_2pt=prof_2pt, p_of_k_a=p_of_k_a,
                               get_1h=get_1h,
                               get_2h=get_2h, smooth_transition=smooth_transition, suppress_1h=suppress_1h)
    return HaloModelPk2D(a=jnp.asarray(a), ln_k=jnp.asarray(ln_k), ln_p=jnp.log(p))
