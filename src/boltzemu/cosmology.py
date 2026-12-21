"""The Cosmology object: parameters, backend selection, and equations (1) and (5) of plan.md."""

import dataclasses
from typing import Callable, Optional, Union

import equinox as eqx
import jax
import jax.numpy as jnp

from boltzemu.backends.growth import ode as growth_ode, pinn as growth_pinn
from boltzemu.backends.nonlinear import halofit
from boltzemu.backends.transfer import eisenstein_hu, emulator as transfer_emulator
from boltzemu.background import Expansion, radiation_density
from boltzemu.constants import C_KM_S, K_PIVOT, SIGMA8_K_MAX, SIGMA8_K_MIN, SIGMA8_N_K, SIGMA8_R
from boltzemu.modified_gravity import MuSigmaMG

# every backend is JAX, so jit, vmap and grad apply; CLASS itself is the reference (backends.class_runs: training
# data, tests and notebooks), never a backend
TRANSFER_BACKENDS = {"eisenstein_hu": eisenstein_hu.transfer, "emulator": transfer_emulator.transfer}
GROWTH_BACKENDS = {"ode": growth_ode.growth, "pinn": growth_pinn.growth}


def top_hat(x):
    """Fourier transform of a spherical top hat, W(x) = 3 (sin x - x cos x) / x^3."""
    return 3 * (jnp.sin(x) - x * jnp.cos(x)) / x**3


class Cosmology(eqx.Module):
    """Flat cosmology. Give exactly one of sigma8 or A_s.

    Beyond LCDM: massive neutrinos (sum of masses m_nu in eV, shared by n_massive_nu degenerate
    species; the remaining species of N_EFF are massless) and dark energy with
    w(a) = w0 + wa (1 - a). The background (Cosmology.expansion) and the "ode" backend
    support them; the "emulator" and "pinn" backends support 3 degenerate massive species
    with w0 and wa (dark energy other than Lambda only together with massive neutrinos; models.py);
    eisenstein_hu supports LCDM only, and raises an error otherwise.

    matter chooses the spectrum: "cb" (cold dark matter and baryons, the default; what galaxy
    clustering uses) or "total" (all matter, with the massive neutrinos; what lensing sees). sigma8
    is that of the chosen spectrum. Without massive neutrinos the two are the same. The A_s
    normalisation is exact for LCDM only; with massive neutrinos, normalise with sigma8.

    Immutable (an Equinox module), and every backend is JAX (eisenstein_hu, emulator, ode, pinn), so jit,
    vmap and grad apply to its parameters.

    Emulators, as in CCL (transfer_function=, matter_power_spectrum=): transfer="emulator" and growth="pinn"
    use the shipped default set, and another trained family is passed as transfer=bp.emulator.load(...) or
    growth=bp.emulator.load(...). transfer= also takes an emulator of the linear P(k, z) itself
    (emulator.power): it then gives the linear spectrum everywhere (sigma8, sigmaR, halofit, the halo model,
    angular spectra), used as it is (sigma8 or A_s only feed it, as its inputs); it is one spectrum, so
    matter="cb" and "total" both use it unless it was trained for both. matter_power_spectrum= is "halofit"
    or an emulator of the nonlinear P(k, z). The growth backend still gives D(z) and f(z) (redshift-space
    distortions, ISW, P above the emulator's redshifts).

    mg_parametrization=MuSigmaMG(mu_0=..., sigma_0=...) modifies gravity, as in CCL (boltzemu.modified_gravity):
    mu changes the growth of structure, Sigma the lensing. The growth networks and the emulators of P(k, z) itself
    assume general relativity: mu_0 needs growth="ode".
    """

    omega_cdm: float
    omega_b: float
    h: float
    n_s: float
    sigma8: Optional[float] = None
    A_s: Optional[float] = None
    m_nu: float = 0.0
    w0: float = -1.0
    wa: float = 0.0
    n_massive_nu: int = eqx.field(static=True, default=0)
    transfer: Union[str, Callable] = eqx.field(static=True, default="eisenstein_hu")
    growth: Union[str, Callable] = eqx.field(static=True, default="ode")
    matter: str = eqx.field(static=True, default="cb")
    matter_power_spectrum: Union[str, Callable] = eqx.field(static=True, default="halofit")
    mg_parametrization: Optional[MuSigmaMG] = None

    def __init__(self, omega_cdm=None, omega_b=None, h=None, n_s=None, sigma8=None, A_s=None, m_nu=0.0, w0=-1.0,
                 wa=0.0, n_massive_nu=0, transfer="eisenstein_hu", growth="ode", matter="cb", *,
                 matter_power_spectrum="halofit", mg_parametrization=None, Omega_c=None, Omega_b=None):  # noqa: N803 (CCL's names)
        """The densities are physical, omega = Omega h^2 (omega_cdm, omega_b). CCL's density parameters
        Omega_c and Omega_b are accepted instead and converted with h."""
        if h is None or n_s is None:
            raise TypeError("h and n_s are required")
        for physical, fraction, name in ((omega_cdm, Omega_c, "cdm"), (omega_b, Omega_b, "b")):
            if (physical is None) == (fraction is None):
                pair = ("omega_cdm", "Omega_c") if name == "cdm" else ("omega_b", "Omega_b")
                raise TypeError(f"give exactly one of {pair[0]} (physical, Omega h^2) or {pair[1]} (as in CCL)")
        self.omega_cdm = omega_cdm if omega_cdm is not None else Omega_c * h**2
        self.omega_b = omega_b if omega_b is not None else Omega_b * h**2
        self.h, self.n_s, self.sigma8, self.A_s = h, n_s, sigma8, A_s
        self.m_nu, self.w0, self.wa, self.n_massive_nu = m_nu, w0, wa, n_massive_nu
        self.transfer, self.growth, self.matter = transfer, growth, matter
        self.matter_power_spectrum, self.mg_parametrization = matter_power_spectrum, mg_parametrization

    def __check_init__(self):
        if not callable(self.transfer) and self.transfer not in TRANSFER_BACKENDS:
            raise ValueError(f"transfer must be one of {tuple(TRANSFER_BACKENDS)}, or a function (cosmo, k) -> T")
        if not callable(self.growth) and self.growth not in GROWTH_BACKENDS:
            raise ValueError(f"growth must be one of {tuple(GROWTH_BACKENDS)}, or a function (cosmo, z) -> D")
        if not callable(self.matter_power_spectrum) and self.matter_power_spectrum != "halofit":
            raise ValueError('matter_power_spectrum must be "halofit" or a function (cosmo, k, z) -> P, such as an '
                             "emulator of the nonlinear spectrum")
        if self.matter not in ("cb", "total"):
            raise ValueError('matter must be "cb" (cold dark matter and baryons) or "total"')
        if (self.sigma8 is None) == (self.A_s is None):
            raise ValueError("give exactly one of sigma8 or A_s")
        if not isinstance(self.m_nu, jax.core.Tracer) and float(self.m_nu) > 0 and self.n_massive_nu == 0:
            raise ValueError("m_nu > 0 needs n_massive_nu >= 1 (the number of degenerate massive species)")
        if self.mg_parametrization is not None:
            if not isinstance(self.mg_parametrization, MuSigmaMG):
                raise ValueError("mg_parametrization must be None or a MuSigmaMG")
            if self.mg_parametrization.changes_growth():
                if self.growth == "pinn" or isinstance(self.growth, growth_pinn.GrowthNetworks):
                    raise ValueError('the growth networks assume general relativity: with mu_0, use growth="ode"')
                if self.emulated_linear_power or callable(self.matter_power_spectrum):
                    raise ValueError("an emulator of P(k, z) itself does not know mu_0: use an emulator of the "
                                     "transfer function (transfer='emulator') and halofit")

    def is_lcdm(self):
        """True for flat LCDM with massless neutrinos (what every backend supports)."""
        if self.n_massive_nu:
            return False
        values = (self.w0, self.wa)
        if any(isinstance(v, jax.core.Tracer) for v in values):
            return True                                     # unknown inside jit; checked outside
        return float(self.w0) == -1.0 and float(self.wa) == 0.0

    @property
    def emulated_linear_power(self):
        """True if transfer= is an emulator of the linear P(k, z) itself."""
        return getattr(self.transfer, "kind", None) == "linear_power"

    def require_lcdm(self, backend):
        """Raise if a backend that supports only LCDM is asked for anything else."""
        if not self.is_lcdm():
            raise NotImplementedError(f"the {backend} backend supports only flat LCDM with massless neutrinos "
                                      "(m_nu = 0, w0 = -1, wa = 0); use the 'class' backend")

    @property
    def omega_m(self):
        """Clustering matter density parameter today, Omega_cb = (omega_cdm + omega_b) / h^2 (no neutrinos)."""
        return (self.omega_cdm + self.omega_b) / self.h**2

    @property
    def omega_r(self):
        """Radiation density parameter today: photons and the massless neutrino species."""
        return radiation_density(self.h, self.n_massive_nu)

    @property
    def expansion(self):
        """The background expansion history (boltzemu.background.Expansion)."""
        return Expansion(omega_cb=self.omega_m, omega_r=self.omega_r, h=self.h, m_nu=self.m_nu,
                         w0=self.w0, wa=self.wa, n_massive=self.n_massive_nu,
                         mu_0=0.0 if self.mg_parametrization is None else self.mg_parametrization.mu_0)

    def lensing_strength(self, a):
        """1 + Sigma(a): how much stronger gravity bends light than in general relativity (modified_gravity)."""
        if self.mg_parametrization is None:
            return 1.0
        return 1.0 + self.mg_parametrization.sigma_0 * self.expansion.dark_energy_ratio(a)

    @property
    def H0(self):
        """Hubble constant in 1/Mpc (c = 1)."""
        return 100 * self.h / C_KM_S

    def transfer_function(self, k, z=0.0):
        """T(k, z), k in 1/Mpc, from the selected backend: shape (n_z, *k.shape).

        Only the emulator depends on z (it includes CLASS's scale-dependent growth near the horizon);
        the other backends return the same T(k) at every redshift."""
        if self.emulated_linear_power:
            raise ValueError("transfer= is an emulator of the linear P(k, z) itself: there is no separate T(k)")
        backend = self.transfer if callable(self.transfer) else TRANSFER_BACKENDS[self.transfer]
        z = jnp.atleast_1d(jnp.asarray(z, dtype=float))
        k = jnp.asarray(k, dtype=float)
        if getattr(backend, "redshift_dependent", False) or getattr(backend, "__module__", None) == \
                transfer_emulator.__name__:
            return backend(self, k, z)
        return jnp.broadcast_to(backend(self, k), (len(z),) + k.shape)

    def growth_factor(self, z):
        """D(z), normalised to D = a deep in matter domination."""
        backend = self.growth if callable(self.growth) else GROWTH_BACKENDS[self.growth]
        return backend(self, z)

    def _power(self, k, z, A_s):
        # equation (1); an emulated linear spectrum is used as it is
        if self.emulated_linear_power:
            return self.transfer(self, k, z)
        k = jnp.asarray(k, dtype=float)
        transfer = self.transfer_function(k, z)                # (n_z, *k.shape)
        growth = jnp.reshape(self.growth_factor(z), (-1,) + (1,) * k.ndim)
        prefactor = 8 * jnp.pi**2 / 25 * A_s / (self.omega_m**2 * self.H0**4)
        return prefactor * (k / K_PIVOT) ** (self.n_s - 1) * k * transfer**2 * growth**2

    def sigma_r(self, radius, A_s):
        """sigma(R) at z = 0 for a given A_s, radius R in Mpc, equation (5)."""
        k = jnp.logspace(jnp.log10(SIGMA8_K_MIN), jnp.log10(SIGMA8_K_MAX), SIGMA8_N_K)    # 1/Mpc
        integrand = k**3 * self._power(k, 0.0, A_s)[0] * top_hat(k * radius) ** 2 / (2 * jnp.pi**2)
        return jnp.sqrt(jnp.trapezoid(integrand, jnp.log(k)))

    def amplitude(self):
        """A_s: given directly, or fixed by sigma8 (not used by an emulated linear spectrum)."""
        if self.emulated_linear_power:
            return jnp.asarray(1.0 if self.A_s is None else self.A_s)
        if self.A_s is not None:
            return self.A_s
        return (self.sigma8 / self.sigma_r(SIGMA8_R / self.h, 1.0)) ** 2

    def linear_power(self, k, z):
        """Linear P(k, z) in Mpc^3, k in 1/Mpc. Shape (len(z), *k.shape)."""
        return self._power(k, z, self.amplitude())

    def nonlinear_power(self, k, z):
        """Nonlinear P(k, z) in Mpc^3, k in 1/Mpc, from matter_power_spectrum: halofit (on the linear spectrum;
        boltzemu.backends.nonlinear.halofit) or an emulator. Shape (len(z), *k.shape)."""
        if callable(self.matter_power_spectrum):
            return self.matter_power_spectrum(self, k, jnp.atleast_1d(jnp.asarray(z, dtype=float)))
        return halofit.nonlinear_power(self, k, z)

    def with_matter(self, matter):
        """The same cosmology for another spectrum ("cb" or "total"), at the same primordial amplitude
        (so that sigma8 keeps referring to the spectrum it was given for). Without massive neutrinos the two are
        the same spectrum, and with an emulated spectrum (linear or nonlinear) its inputs are kept: the parameters
        are then unchanged."""
        if matter == self.matter:
            return self
        if not self.n_massive_nu or self.emulated_linear_power or callable(self.matter_power_spectrum):
            return dataclasses.replace(self, matter=matter)
        return dataclasses.replace(self, matter=matter, sigma8=None, A_s=self.amplitude())
