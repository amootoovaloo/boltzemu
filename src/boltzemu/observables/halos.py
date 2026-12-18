"""The halo model (CCL's halos): mass definitions, mass functions, halo bias, concentration, the NFW profile,
and the halo-model power spectrum, trispectrum and super-sample response.

    hmc = bp.halos.HMCalculator(mass_function=bp.halos.MassFuncTinker08(mass_def="200m"),
                                halo_bias=bp.halos.HaloBiasTinker10(mass_def="200m"), mass_def="200m")
    nfw = bp.halos.HaloProfileNFW(mass_def="200m", concentration=bp.halos.ConcentrationDuffy08(mass_def="200m"))
    pk = bp.halos.halomod_power_spectrum(cosmo, hmc, k, a, nfw)
    tk = bp.halos.halomod_Tk3D_1h(cosmo, hmc, nfw)                   # for bp.angular_cl_cov_cNG(..., t_of_kk_a=tk)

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
from jax.scipy.special import sici

from boltzemu.constants import (
    DELTA_C_EDS,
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
from boltzemu.observables import covariances, power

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
    "matter"), or Delta = "vir" (Bryan & Norman 1998)."""

    delta: Union[float, str] = eqx.field(static=True)
    rho_type: str = eqx.field(static=True)

    def __check_init__(self):
        if self.rho_type not in ("critical", "matter"):
            raise ValueError("rho_type must be 'critical' or 'matter'")
        if isinstance(self.delta, str) and self.delta != "vir":
            raise ValueError("delta must be a number or 'vir'")

    @property
    def name(self):
        return "vir" if self.delta == "vir" else f"{int(self.delta)}{self.rho_type[0]}"

    def get_delta(self, cosmo, a):
        """Delta with respect to this definition's density."""
        if self.delta != "vir":
            return self.delta
        om = omega_m_of_a(cosmo, a)
        x = om - 1
        delta = 18 * np.pi**2 + 82 * x - 39 * x**2
        return delta / om if self.rho_type == "matter" else delta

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


def _mass_def(value):
    """A MassDef from itself or a name ("200m", "200c", "500c", "vir")."""
    if isinstance(value, MassDef):
        return value
    names = {"200m": MassDef200m, "200c": MassDef200c, "500c": MassDef500c, "vir": MassDefVir}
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

    def fsigma(self, cosmo, sigma, a):
        raise NotImplementedError

    def __call__(self, cosmo, m, a):
        sigma, slope = _sigma_and_slope(cosmo, m, a)
        return self.fsigma(cosmo, sigma, a) * rho_m(cosmo) * -slope / jnp.asarray(m)


_TINKER_DELTA = np.log10([200.0, 300.0, 400.0, 600.0, 800.0, 1200.0, 1600.0, 2400.0, 3200.0])


def _tinker(table, log_delta):
    return jnp.interp(log_delta, _TINKER_DELTA, jnp.asarray(table))


class MassFuncTinker08(_MassFunction):
    """Tinker et al. (2008), for spherical-overdensity masses."""

    mass_def: MassDef = eqx.field(static=True, default=MassDef200m, converter=_mass_def)

    def fsigma(self, cosmo, sigma, a):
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

    def fsigma(self, cosmo, sigma, a):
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

    def fsigma(self, cosmo, sigma, a):
        nu = _delta_c(cosmo, a, self.use_delta_c_fit) / sigma
        return nu * 0.21615998645 * (1 + (0.707 * nu**2) ** -0.3) * jnp.exp(-0.707 * nu**2 / 2)


class MassFuncPress74(_MassFunction):
    """Press & Schechter (1974)."""

    mass_def: MassDef = eqx.field(static=True, default=MassDef200m, converter=_mass_def)

    def fsigma(self, cosmo, sigma, a):
        nu = DELTA_C_EDS / sigma
        return np.sqrt(2 / np.pi) * nu * jnp.exp(-0.5 * nu**2)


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


class HaloProfileNFW(eqx.Module):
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

    def get_normalization(self, cosmo, a, hmc=None):
        """The matter density that turns the profile into a density contrast (CCL's normalisation)."""
        return rho_m(cosmo)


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

    def I_0_2(self, cosmo, k, a, prof, prof2=None):  # noqa: N802
        """int n(M) u1(k|M) u2(k|M) dlog10 M."""
        mf, mf0, _, _ = self.ingredients(cosmo, a)
        return self._over_mf(self._product(cosmo, k, a, prof, prof2), mf, mf0)

    def I_1_2(self, cosmo, k, a, prof, prof2=None):  # noqa: N802
        """int n(M) b(M) u1(k|M) u2(k|M) dlog10 M."""
        mf, _, bf, mbf0 = self.ingredients(cosmo, a)
        return self._over_mf(self._product(cosmo, k, a, prof, prof2), mf * bf, mbf0)

    def I_0_22(self, cosmo, k, a, prof, prof2=None, prof3=None, prof4=None):  # noqa: N802
        """int n(M) u1(k1|M) u2(k1|M) u3(k2|M) u4(k2|M) dlog10 M, shape (n_k2, n_k1) as CCL."""
        mf, mf0, _, _ = self.ingredients(cosmo, a)
        prof3 = prof if prof3 is None else prof3
        u12 = self._product(cosmo, k, a, prof, prof2)                         # (n_k, n_M)
        u34 = self._product(cosmo, k, a, prof3, prof4 if prof4 is not None else prof2)
        return self._over_mf(u12[None, :, :] * u34[:, None, :], mf, mf0)

    def _product(self, cosmo, k, a, prof, prof2):
        u1 = prof.fourier(cosmo, k, self.mass, a).T                             # (n_k, n_M)
        return u1 * u1 if prof2 is None or prof2 == prof else u1 * prof2.fourier(cosmo, k, self.mass, a).T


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


def halomod_power_spectrum(cosmo, hmc, k, a, prof, *, prof2=None, p_of_k_a=None, get_1h=True, get_2h=True,
                           smooth_transition=None, suppress_1h=None):
    """P(k, a) of the halo model: [I_1_1(prof) I_1_1(prof2) P_lin + I_0_2] / (rho1 rho2). smooth_transition
    (alpha(a)) and suppress_1h (k_star(a)) are CCL's options. Shape (n_a, n_k), or (n_k,) for a number a."""
    k = jnp.atleast_1d(jnp.asarray(k, dtype=float))
    prof2 = prof if prof2 is None else prof2
    spectrum = _spectrum(p_of_k_a)

    def one(a):
        norm = prof.get_normalization(cosmo, a) * prof2.get_normalization(cosmo, a)
        two_halo = 0.0
        if get_2h:
            i11 = hmc.I_1_1(cosmo, k, a, prof)
            i11_2 = i11 if prof2 == prof else hmc.I_1_1(cosmo, k, a, prof2)
            two_halo = spectrum(cosmo, k, a) * i11 * i11_2
        one_halo = 0.0
        if get_1h:
            one_halo = hmc.I_0_2(cosmo, k, a, prof, prof2)
            if suppress_1h is not None:
                k_star = suppress_1h(a)
                one_halo = one_halo * (k / k_star) ** 4 / (1 + (k / k_star) ** 4)
        if smooth_transition is None:
            return (one_halo + two_halo) / norm
        alpha = smooth_transition(a)
        return (one_halo**alpha + two_halo**alpha) ** (1 / alpha) / norm

    return _each_a(one, a)


def halomod_trispectrum_1h(cosmo, hmc, k, a, prof, *, prof2=None, prof3=None, prof4=None):
    """The 1-halo trispectrum T(k1, k2) = I_0_22 / (rho1 rho2 rho3 rho4): shape (n_a, n_k, n_k)."""
    k = jnp.atleast_1d(jnp.asarray(k, dtype=float))
    prof2 = prof if prof2 is None else prof2
    prof3 = prof if prof3 is None else prof3
    prof4 = prof2 if prof4 is None else prof4

    def one(a):
        norm = 1.0
        for p in (prof, prof2, prof3, prof4):
            norm = norm * p.get_normalization(cosmo, a)
        return hmc.I_0_22(cosmo, k, a, prof, prof2, prof3, prof4) / norm

    return _each_a(one, a)


def halomod_ssc_response(cosmo, hmc, k, a, prof, *, prof2=None, p_of_k_a=None):
    """dP/d delta_b of the halo model (super-sample response), [(47/21 - (1/3) dlnP/dlnk) I_1_1 I_1_1 P + I_1_2]
    / (rho1 rho2), for matter profiles: shape (n_a, n_k)."""
    k = jnp.atleast_1d(jnp.asarray(k, dtype=float))
    prof2 = prof if prof2 is None else prof2
    spectrum = _spectrum(p_of_k_a)

    def one(a):
        norm = prof.get_normalization(cosmo, a) * prof2.get_normalization(cosmo, a)
        i11 = hmc.I_1_1(cosmo, k, a, prof)
        i11_2 = i11 if prof2 == prof else hmc.I_1_1(cosmo, k, a, prof2)
        ln_k = jnp.log(k)
        ln_p, slope = jax.jvp(lambda x: jnp.log(spectrum(cosmo, jnp.exp(x), a)), (ln_k,), (jnp.ones_like(ln_k),))
        return ((47 / 21 - slope / 3) * i11 * i11_2 * jnp.exp(ln_p) + hmc.I_1_2(cosmo, k, a, prof, prof2)) / norm

    return _each_a(one, a)


def _tk3d_grids(lk_arr, a_arr):
    """Default grids of the Tk3D tables (constants.TK3D_*: 64 scale factors 0.1 <= a <= 1, 160 wavenumbers
    1e-4 <= k <= 1e2 1/Mpc; covariances within 0.5% of CCL's with finer grids)."""
    a = np.linspace(TK3D_A_MIN, 1.0, TK3D_N_A) if a_arr is None else np.sort(np.asarray(a_arr, dtype=float))
    if lk_arr is None:
        return a, np.log(np.logspace(np.log10(TK3D_K_MIN), np.log10(TK3D_K_MAX), TK3D_N_K))
    return a, np.asarray(lk_arr, dtype=float)


def halomod_Tk3D_1h(cosmo, hmc, prof, *, prof2=None, prof3=None, prof4=None, lk_arr=None, a_arr=None):  # noqa: N802
    """The 1-halo trispectrum as a Tk3D (for covariances.angular_cl_cov_cNG), interpolated in ln T."""
    a, ln_k = _tk3d_grids(lk_arr, a_arr)
    table = halomod_trispectrum_1h(cosmo, hmc, np.exp(ln_k), a, prof, prof2=prof2, prof3=prof3, prof4=prof4)
    return covariances.Tk3D(a=jnp.asarray(a), ln_k=jnp.asarray(ln_k), table=jnp.log(jnp.swapaxes(table, 1, 2)),
                            is_log=True)


def halomod_Tk3D_SSC(cosmo, hmc, prof, *, prof2=None, prof3=None, prof4=None, p_of_k_a=None, lk_arr=None,  # noqa: N802
                     a_arr=None):
    """The super-sample response product dP12/d delta_b dP34/d delta_b as a factorised Tk3D (for
    covariances.angular_cl_cov_SSC), interpolated in ln (dP/d delta_b); matter profiles."""
    a, ln_k = _tk3d_grids(lk_arr, a_arr)
    k = np.exp(ln_k)
    response12 = halomod_ssc_response(cosmo, hmc, k, a, prof, prof2=prof2, p_of_k_a=p_of_k_a)
    prof3 = prof if prof3 is None else prof3
    prof4 = (prof2 if prof2 is not None else prof3) if prof4 is None else prof4
    same = prof3 == prof and prof4 == (prof if prof2 is None else prof2)
    response34 = response12 if same else halomod_ssc_response(cosmo, hmc, k, a, prof3, prof2=prof4, p_of_k_a=p_of_k_a)
    return covariances.Tk3D(a=jnp.asarray(a), ln_k=jnp.asarray(ln_k), pk1=jnp.log(response12),
                            pk2=jnp.log(response34), is_log=True)
