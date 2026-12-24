r"""The Cosmology object: its parameters, the choice of backends, and the linear power spectrum built from them.

$$
P(k, z) = \frac{8\pi^2}{25} \frac{A_s}{\Omega_m^2 H_0^4} \left(\frac{k}{k_\mathrm{pivot}}\right)^{n_s - 1}
k\, T^2(k, z)\, D^2(z).
$$
"""

import copy
from typing import Callable, Optional, Union

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from boltzemu.backends.growth import ode as growth_ode
from boltzemu.backends.nonlinear import halofit
from boltzemu.backends.transfer import eisenstein_hu, emulator as transfer_emulator
from boltzemu.background import Expansion, radiation_density
from boltzemu.constants import PHYSICS, SIGMA8
from boltzemu.modified_gravity import MuSigmaMG
from boltzemu.neutrinos import minimum_sum, nu_masses


# every backend is JAX, so jit, vmap and grad apply; CLASS itself is the reference (backends.class_runs: training
# data, tests and notebooks), never a backend
def of_scale_factors(power, cosmo, k, a):
    """A function (k, a, cosmo) with CCL's shapes, with a leading axis of scale factors always: (n_a, *k.shape)."""
    a = jnp.atleast_1d(jnp.asarray(a, dtype=float))
    k = jnp.asarray(k, dtype=float)
    return jnp.reshape(power(k, a, cosmo), a.shape + k.shape)


def _from_list(masses, mass_split):
    """CCL's list of masses: (sum, split, masses). Zero masses are dropped, as in CCL; a list that is one of the
    named splits for its sum becomes that split (three equal masses, one mass, or a hierarchy), so that every
    backend, the emulators' corrections included, treats it as such; any other list is kept as "list". A traced
    list (inside jit or grad) is kept whole."""
    values = jnp.asarray(masses, dtype=float)
    if isinstance(values, jax.core.Tracer) or isinstance(masses, jax.core.Tracer):
        return jnp.sum(values), "list", values
    values = np.asarray(values)
    nonzero = np.sort(values[values > 0])
    total = float(np.sum(nonzero))
    if len(nonzero) == 0:
        return 0.0, mass_split if mass_split != "list" else "normal", None
    if len(nonzero) == 1:
        return total, "single", None
    if len(nonzero) == 3 and np.allclose(nonzero, total / 3, rtol=_LIST_RTOL, atol=0):
        return total, "equal", None
    for split in HIERARCHIES if len(nonzero) == 3 else ():           # two masses: never a hierarchy
        if total >= minimum_sum(split):
            named = np.sort(np.asarray(nu_masses(m_nu=total, mass_split=split)))
            if np.allclose(nonzero, named, rtol=_LIST_RTOL, atol=_LIST_ATOL):
                return total, split, None
    return total, "list", jnp.asarray(nonzero)


def _massive_species(m_nu, mass_split):
    """The number of massive neutrino species, as CCL counts them: none without mass, one for "single", three
    otherwise. Under jit or grad, where m_nu has no value, the masses are taken to be nonzero."""
    if not isinstance(m_nu, jax.core.Tracer) and float(np.asarray(m_nu)) == 0:
        return 0
    return 1 if mass_split == "single" else 3


def _redshift(a):
    """The redshifts of scale factors, with a leading axis always."""
    return 1 / jnp.atleast_1d(jnp.asarray(a, dtype=float)) - 1


def _ccl_shape(values, a):
    """CCL's shape: without the leading axis of the scale factors when a is a number."""
    return values[0] if np.ndim(a) == 0 else values


TRANSFER_BACKENDS = {"eisenstein_hu": eisenstein_hu.transfer, "emulator": transfer_emulator.transfer}
HIERARCHIES = ("normal", "inverted")
MASS_SPLITS = (*HIERARCHIES, "equal", "single", "list")          # CCL's ("sum" is for nu_masses only)
_LIST_RTOL, _LIST_ATOL = 1e-6, 1e-9                               # a list matches a named split (eV)


def top_hat(x):
    r"""The Fourier transform of a spherical top hat, $W(x) = 3(\sin x - x\cos x)/x^3$."""
    return 3 * (jnp.sin(x) - x * jnp.cos(x)) / x**3


class Cosmology(eqx.Module):
    r"""A cosmology: its parameters, and how its power spectrum is computed.

    Immutable (an Equinox module) and written in JAX, so `jit`, `vmap` and `grad` apply to every parameter. Give
    exactly one of `sigma8` or `A_s`. The densities are physical, $\omega = \Omega h^2$; CCL's `Omega_c` and
    `Omega_b` are accepted instead.

    Which backends cover what:

    - `transfer_function="emulator"`: ΛCDM, three equal massive neutrinos, $w_0$ and $w_a$ (dark energy other than
      Λ only with massive neutrinos); through corrections, a hierarchy, one massive species and $N_\mathrm{eff}$;
      $\Omega_k$ and $T_\mathrm{CMB}$ without training.
    - `transfer_function="eisenstein_hu"`: ΛCDM with massless neutrinos and the standard $N_\mathrm{eff}$, any
      $\Omega_k$ and $T_\mathrm{CMB}$.
    - The growth factor: always the growth equation, with the full background, for everything above.
    - `bp.emulator.load(...)`: another trained family, as `transfer_function=`; `transfer_function=`
      also takes an emulator of the linear $P(k, z)$ itself, and `matter_power_spectrum=` one of the nonlinear
      $P(k, z)$.

    Attributes:
        omega_cdm: Physical density of cold dark matter, $\Omega_c h^2$.
        omega_b: Physical density of baryons, $\Omega_b h^2$.
        h: $H_0 / (100\ \mathrm{km\,s^{-1}\,Mpc^{-1}})$.
        n_s: Spectral index of the primordial spectrum.
        sigma8: Amplitude of the linear spectrum of `matter` today, in spheres of $8\,h^{-1}\mathrm{Mpc}$.
        A_s: Amplitude of the primordial spectrum at $k = 0.05\ \mathrm{Mpc}^{-1}$.
        m_nu: Sum of the neutrino masses, eV; or, as in CCL, a list of masses (zero masses dropped).
        w0: Dark-energy equation of state today, $w(a) = w_0 + w_a (1 - a)$.
        wa: Its evolution, $w_a$.
        n_massive_nu: The number of massive species, from `m_nu` and `mass_split` as CCL counts them (not an
            argument): none if $\sum m_\nu = 0$, one for `"single"`, the length of a list, three otherwise.
        transfer_function: Transfer backend, CCL's name: `"emulator"`, `"eisenstein_hu"`, a family of emulators, an
            emulator of the linear $P$ itself, or a function `(k, a, cosmo) -> T`, as CCL's spectra are called.
        matter: The spectrum: `"cb"` (cold dark matter and baryons, what galaxies trace) or `"total"` (with the massive
            neutrinos, what lensing sees). `sigma8` is that of this spectrum.
        matter_power_spectrum: The nonlinear spectrum: `"halofit"`, an emulator of it, or any spectrum
            `(k, a, cosmo) -> P` (a `Pk2D`, as in CCL).
        mg_parametrization: $\mu$-$\Sigma$ modified gravity (`bp.MuSigmaMG`).
        Omega_k: Curvature today, $\Omega_k = -K/H_0^2$, positive for an open universe.
        Neff: Effective number of neutrino species, the massive ones included (CCL's name).
        T_CMB: CMB temperature today, K.
        mass_split: How $\sum m_\nu$ is shared, as CCL's `mass_split`: `"normal"` (the default) or `"inverted"`
            (three masses with the measured splittings), `"equal"` (three equal masses) or `"single"` (one massive
            species); `"list"` when `m_nu` is a list of masses (also given as `m_nu=[m1, m2, m3]` alone).
        masses: The masses of a list (`mass_split="list"`), in eV; `None` otherwise (not an argument: set from
            `m_nu`). A list that is one of the named splits for its sum becomes that split.

    Notes:
        The linear spectrum is

        $$
        P(k, z) = \frac{8\pi^2}{25} \frac{A_s}{\Omega_m^2 H_0^4} \left(\frac{k}{k_\mathrm{pivot}}\right)^{n_s - 1}
        k\, T^2(k, z)\, D^2(z),
        $$

        with $\Omega_m$ that of cold dark matter and baryons, and $T$ multiplied by $1 - 3K/k^2$ in a curved universe
        (the Poisson equation, $(k^2 - 3K)\Phi \propto \delta$). With `sigma8`, $A_s$ is the one that gives it
        (`primordial_amplitude`). With `A_s`, the amplitude today is that of the mode outside the horizon, where
        $A_s$ is defined, and $D(z)/D(0)$ the growth equation's (`backends.growth.ode.superhorizon_growth_today`):
        within 0.02% of CLASS, massive neutrinos included. With $w \neq -1$ CLASS's perturbations of the dark-energy
        fluid change that amplitude by a few tenths of a percent (0.7% for $w_0 = -0.9$): normalise with `sigma8`.

    Example:
        ```python
        cosmo = bp.Cosmology(omega_cdm=0.12, omega_b=0.0224, h=0.67, n_s=0.965,
                             sigma8=0.81, transfer_function="emulator")
        pk = cosmo.linear_matter_power(k, a)   # Mpc^3: shaped like k for a number a
        ```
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
    n_massive_nu: int = eqx.field(static=True, init=False, default=0)
    transfer_function: Union[str, Callable] = eqx.field(static=True, default="eisenstein_hu")
    matter: str = eqx.field(static=True, default="cb")
    matter_power_spectrum: Union[str, Callable] = eqx.field(static=True, default="halofit")
    mg_parametrization: Optional[MuSigmaMG] = None
    Omega_k: float = 0.0  # noqa: N815 (CCL's name)
    Neff: float = PHYSICS.n_eff  # noqa: N815 (CCL's name)
    T_CMB: float = PHYSICS.t_cmb  # noqa: N815
    mass_split: str = eqx.field(static=True, default="normal")
    masses: Optional[jax.Array] = None

    def __init__(self, omega_cdm=None, omega_b=None, h=None, n_s=None, sigma8=None, A_s=None, m_nu=0.0, w0=-1.0,
                 wa=0.0, transfer_function="eisenstein_hu", matter="cb", *,
                 matter_power_spectrum="halofit", mg_parametrization=None, Omega_c=None, Omega_b=None,  # noqa: N803 (CCL's names)
                 Omega_k=0.0, Neff=PHYSICS.n_eff, T_CMB=PHYSICS.t_cmb, mass_split="normal"):  # noqa: N803
        """Build a cosmology; the arguments are the attributes (see the class), with CCL's `Omega_c` and `Omega_b`
        accepted in place of `omega_cdm` and `omega_b`."""
        if h is None or n_s is None:
            raise TypeError("h and n_s are required")
        for physical, fraction, name in ((omega_cdm, Omega_c, "cdm"), (omega_b, Omega_b, "b")):
            if (physical is None) == (fraction is None):
                pair = ("omega_cdm", "Omega_c") if name == "cdm" else ("omega_b", "Omega_b")
                raise TypeError(f"give exactly one of {pair[0]} (physical, Omega h^2) or {pair[1]} (as in CCL)")
        self.omega_cdm = omega_cdm if omega_cdm is not None else Omega_c * h**2
        self.omega_b = omega_b if omega_b is not None else Omega_b * h**2
        self.h, self.n_s, self.sigma8, self.A_s = h, n_s, sigma8, A_s
        masses = None
        if np.ndim(m_nu) > 0:                                        # CCL's list of masses
            m_nu, mass_split, masses = _from_list(m_nu, mass_split)
        elif mass_split == "list":
            raise ValueError('mass_split="list" needs m_nu to be a list of masses, as in CCL')
        self.m_nu, self.w0, self.wa, self.masses = m_nu, w0, wa, masses
        self.Omega_k, self.Neff, self.T_CMB, self.mass_split = Omega_k, Neff, T_CMB, mass_split
        self.n_massive_nu = len(masses) if masses is not None else _massive_species(m_nu, mass_split)
        self.transfer_function, self.matter = transfer_function, matter
        self.matter_power_spectrum, self.mg_parametrization = matter_power_spectrum, mg_parametrization

    def __check_init__(self):
        self._check_backends()
        if (self.sigma8 is None) == (self.A_s is None):
            raise ValueError("give exactly one of sigma8 or A_s")
        self._check_neutrinos()
        self._check_modified_gravity()

    def _check_backends(self):
        if not callable(self.transfer_function) and self.transfer_function not in TRANSFER_BACKENDS:
            raise ValueError(f"transfer_function must be one of {tuple(TRANSFER_BACKENDS)}, or a function "
                             "(k, a, cosmo) -> T")
        if not callable(self.matter_power_spectrum) and self.matter_power_spectrum != "halofit":
            raise ValueError('matter_power_spectrum must be "halofit" or a function `(k, a, cosmo) -> P`, such as an '
                             "emulator of the nonlinear spectrum")
        if self.matter not in ("cb", "total"):
            raise ValueError('matter must be "cb" (cold dark matter and baryons) or "total"')

    def _check_neutrinos(self):
        if self.mass_split not in MASS_SPLITS:
            raise ValueError(f"mass_split must be one of {MASS_SPLITS}")
        if isinstance(self.m_nu, jax.core.Tracer):                      # traced: its value is unknown here
            return
        if self.mass_split in HIERARCHIES and 0 < float(self.m_nu) < minimum_sum(self.mass_split):
            raise ValueError(f"m_nu = {float(self.m_nu)} eV is below the smallest sum the {self.mass_split} hierarchy "
                             f"allows, {minimum_sum(self.mass_split):.4f} eV")

    def _check_modified_gravity(self):
        if self.mg_parametrization is None:
            return
        if not isinstance(self.mg_parametrization, MuSigmaMG):
            raise ValueError("mg_parametrization must be None or a MuSigmaMG")
        if not self.mg_parametrization.changes_growth():
            return
        if self.emulated_linear_power or callable(self.matter_power_spectrum):
            raise ValueError("an emulator of P(k, z) itself does not know mu_0: use an emulator of the "
                             "transfer function (transfer_function='emulator') and halofit")

    def is_lcdm(self):
        r"""True for ΛCDM with massless neutrinos and $N_\mathrm{eff} = 3.044$, what every backend supports (with any
        curvature).
        """
        if self.n_massive_nu or isinstance(self.Neff, jax.core.Tracer) or float(self.Neff) != PHYSICS.n_eff:
            return False
        values = (self.w0, self.wa)
        if any(isinstance(v, jax.core.Tracer) for v in values):
            return True                                     # unknown inside jit; checked outside
        return float(self.w0) == -1.0 and float(self.wa) == 0.0

    def is_flat(self):
        r"""True if $\Omega_k$ is known to be zero (a traced $\Omega_k$ counts as curved)."""
        return not isinstance(self.Omega_k, jax.core.Tracer) and float(self.Omega_k) == 0.0

    @property
    def curvature(self):
        r"""The curvature $K = -\Omega_k H_0^2$, in $\mathrm{Mpc}^{-2}$: positive for a closed universe."""
        return -self.Omega_k * self.H0**2

    @property
    def emulated_linear_power(self):
        r"""True if `transfer_function=` is an emulator of the linear $P(k, z)$ itself."""
        return getattr(self.transfer_function, "kind", None) == "linear_power"

    def require_lcdm(self, backend):
        """Raise if a backend that supports only LCDM is asked for anything else."""
        if not self.is_lcdm():
            raise NotImplementedError(f"the {backend} backend supports only LCDM with massless neutrinos "
                                      "(m_nu = 0, w0 = -1, wa = 0, Neff = 3.044)")

    @property
    def omega_m(self):
        r"""The density parameter of clustering matter today, without the neutrinos:

        $$
        \Omega_{cb} = \frac{\omega_\mathrm{cdm} + \omega_b}{h^2}.
        $$
        """
        return (self.omega_cdm + self.omega_b) / self.h**2

    @property
    def omega_r(self):
        """Radiation density parameter today: photons and the massless neutrino species."""
        return radiation_density(self.h, self.n_massive_nu, self.Neff, self.T_CMB)

    @property
    def expansion(self):
        """The background expansion history (`boltzemu.background.Expansion`)."""
        if self.masses is not None:
            masses = self.masses
        elif self.mass_split in HIERARCHIES and self.n_massive_nu:
            masses = nu_masses(m_nu=jnp.asarray(self.m_nu, dtype=float), mass_split=self.mass_split)
        else:
            masses = None
        return Expansion(omega_cb=self.omega_m, omega_r=self.omega_r, h=self.h, m_nu=self.m_nu,
                         w0=self.w0, wa=self.wa, n_massive=self.n_massive_nu,
                         mu_0=0.0 if self.mg_parametrization is None else self.mg_parametrization.mu_0,
                         omega_k=self.Omega_k, n_eff=self.Neff, t_cmb=self.T_CMB, masses=masses)

    def lensing_strength(self, a):
        r"""$1 + \Sigma(a)$: how much more strongly gravity bends light than in general relativity."""
        if self.mg_parametrization is None:
            return 1.0
        return 1.0 + self.mg_parametrization.sigma_0 * self.expansion.dark_energy_ratio(a)

    @property
    def H0(self):
        r"""The Hubble constant in $\mathrm{Mpc}^{-1}$, with $c = 1$."""
        return 100 * self.h / PHYSICS.c_km_s

    # --------------------------------------------------------------------------------------------------------
    # CCL's methods: functions of the scale factor, of CCL's names and shapes (a number a gives an array shaped
    # like k; an array of a adds a leading axis)

    def linear_matter_power(self, k, a):
        r"""The linear matter power spectrum of `matter`, CCL's `linear_matter_power`.

        Args:
            k: Wavenumbers, $\mathrm{Mpc}^{-1}$ (any shape).
            a: Scale factors (a number or an array).

        Returns:
            $P(k, a)$ in $\mathrm{Mpc}^3$: shaped like `k` for a number `a`, (n_a, *k.shape) for an array.

        Notes:
            $$
            P(k, a) = \frac{8\pi^2}{25} \frac{A_s}{\Omega_m^2 H_0^4} \left(\frac{k}{k_\mathrm{pivot}}\right)^{n_s - 1}
            k\, T^2(k, a)\, D^2(a),
            $$

            with $k_\mathrm{pivot} = 0.05\ \mathrm{Mpc}^{-1}$; an emulator of $P(k, z)$ itself is used as it is.
        """
        return _ccl_shape(self._linear_power(k, _redshift(a)), a)

    def nonlin_matter_power(self, k, a):
        r"""The nonlinear matter power spectrum of `matter`, from `matter_power_spectrum`, CCL's
        `nonlin_matter_power`.

        Halofit (Takahashi et al. 2012, with Bird et al.'s neutrino correction) on the linear spectrum, or an
        emulator.

        Args:
            k: Wavenumbers, $\mathrm{Mpc}^{-1}$ (any shape).
            a: Scale factors (a number or an array).

        Returns:
            $P_\mathrm{NL}(k, a)$ in $\mathrm{Mpc}^3$, shaped as `linear_matter_power`.
        """
        return _ccl_shape(self._nonlinear_power(k, _redshift(a)), a)

    def growth_factor(self, a, clustering="matter"):
        r"""The growth factor normalised today, $D(a)/D(1)$: CCL's `growth_factor`.

        With massive neutrinos two growth factors differ (`clustering`). CCL's, the default, lets the neutrinos
        cluster with the rest of the matter, as on scales above their free-streaming length:
        $\tfrac{3}{2}\Omega_\mathrm{m}(a)$ sources the growth equation, neutrinos included. With `"cb"` only cold
        dark matter and baryons cluster, $\tfrac{3}{2}\Omega_\mathrm{cb}(a)$: the growth on the smaller scales
        where $P(k)$ is used (that of `linear_matter_power`), up to 1% different at $a = 0.1$ for
        $\sum m_\nu = 0.1$ eV. Without massive neutrinos the two are the same.

        Args:
            a: Scale factors (a number or an array).
            clustering: `"matter"` (CCL's) or `"cb"`.

        Returns:
            $D(a)/D(1)$, shaped like `a`.
        """
        growth = self._growth_of(clustering)
        return _ccl_shape(growth(_redshift(a)) / growth(jnp.zeros(1))[0], a)

    def growth_factor_unnorm(self, a, clustering="matter"):
        r"""The growth factor normalised to $D = a$ deep in matter domination, CCL's `growth_factor_unnorm`.

        Args:
            a: Scale factors (a number or an array).
            clustering: `"matter"` (CCL's) or `"cb"`, as for `growth_factor`.

        Returns:
            $D(a)$, shaped like `a`.
        """
        return _ccl_shape(self._growth_of(clustering)(_redshift(a)), a)

    def growth_rate(self, a, clustering="matter"):
        r"""The growth rate $f(a) = d\ln D / d\ln a$, CCL's `growth_rate`, by automatic differentiation of the growth
        equation.

        Args:
            a: Scale factors (a number or an array).
            clustering: `"matter"` (CCL's) or `"cb"`, as for `growth_factor`.

        Returns:
            $f(a)$, shaped like `a`.
        """
        growth = self._growth_of(clustering)

        def log_d(ln_a):
            return jnp.log(growth(jnp.atleast_1d(jnp.exp(-ln_a) - 1))[0])

        rate = jax.vmap(jax.grad(log_d))(jnp.log(jnp.atleast_1d(jnp.asarray(a, dtype=float))))
        return _ccl_shape(rate, a)

    def transfer(self, k, a=1.0):
        r"""The transfer function of the selected backend (CCL has no counterpart).

        Only the emulator depends on $a$ (it includes CLASS's scale-dependent growth near the horizon); the other
        backends return the same $T(k)$ at every time.

        Args:
            k: Wavenumbers, $\mathrm{Mpc}^{-1}$ (any shape).
            a: Scale factors (a number or an array).

        Returns:
            $T(k, a)$, shaped as `linear_matter_power`.
        """
        return _ccl_shape(self._transfer(k, _redshift(a)), a)

    # --------------------------------------------------------------------------------------------------------
    # the same, of the redshift, with a leading axis always: what the backends and the CCL port use

    def _transfer(self, k, z=0.0):
        """T(k, z) of shape (n_z, *k.shape)."""
        if self.emulated_linear_power:
            raise ValueError("transfer_function= is an emulator of the linear P(k, z) itself: there is no separate "
                             "T(k)")
        z = jnp.atleast_1d(jnp.asarray(z, dtype=float))
        k = jnp.asarray(k, dtype=float)
        if callable(self.transfer_function):                     # one's own, as CCL's: (k, a, cosmo)
            values = self.transfer_function(k, 1 / (1 + z), self)
            return jnp.broadcast_to(values, (len(z),) + k.shape)  # one independent of time is k-shaped
        if self.transfer_function == "emulator":
            return TRANSFER_BACKENDS["emulator"](self, k, z)
        return jnp.broadcast_to(TRANSFER_BACKENDS[self.transfer_function](self, k), (len(z),) + k.shape)

    def _growth(self, z):
        """D(z) of cold dark matter and baryons, normalised to D = a deep in matter domination: the growth of P(k)."""
        return growth_ode.growth(self, z)

    def _growth_ccl(self, z):
        """D(z) as CCL defines it: the massive neutrinos cluster with the rest of the matter."""
        return growth_ode.growth(self, z, clustering="matter")

    def _growth_of(self, clustering):
        if clustering not in growth_ode.CLUSTERING:
            raise ValueError(f"clustering must be one of {growth_ode.CLUSTERING}")
        return self._growth_ccl if clustering == "matter" else self._growth

    def _power(self, k, z, A_s):
        # equation (1); an emulated linear spectrum is used as it is
        if self.emulated_linear_power:
            return of_scale_factors(self.transfer_function, self, k, 1 / (1 + jnp.atleast_1d(z)))
        k = jnp.asarray(k, dtype=float)
        z = jnp.atleast_1d(jnp.asarray(z, dtype=float))
        transfer = self._transfer(k, z)               # (n_z, *k.shape)
        if self.A_s is None:                  # normalised by sigma8: the amplitude below would cancel
            growth = jnp.reshape(self._growth(z), (-1,) + (1,) * k.ndim)
        else:                                 # by A_s, defined outside the horizon: that mode's growth today
            growth = jnp.reshape(self._growth(z) * self._superhorizon_factor(), (-1,) + (1,) * k.ndim)
        prefactor = 8 * jnp.pi**2 / 25 * A_s / (self.omega_m**2 * self.H0**4)
        if not self.is_flat():                                    # the Poisson equation: (k^2 - 3 K) Phi
            transfer = transfer * (1 + 3 * self.Omega_k * self.H0**2 / k**2)
        return prefactor * (k / PHYSICS.k_pivot) ** (self.n_s - 1) * k * transfer**2 * growth**2

    def sigma_r(self, radius, A_s):
        r"""The rms linear fluctuation in spheres of radius $R$ today, for a given $A_s$.

        Args:
            radius: $R$, Mpc.
            A_s: The primordial amplitude.

        Returns:
            $\sigma(R)$.

        Notes:
            $$
            \begin{gathered}
            \sigma^2(R) = \int \frac{k^3 P(k, 0)}{2\pi^2}\, W^2(kR)\, d\ln k, \\
            W(x) = \frac{3(\sin x - x\cos x)}{x^3}.
            \end{gathered}
            $$
        """
        k = jnp.asarray(SIGMA8.k_grid)    # 1/Mpc
        integrand = k**3 * self._power(k, 0.0, A_s)[0] * top_hat(k * radius) ** 2 / (2 * jnp.pi**2)
        return jnp.sqrt(jnp.trapezoid(integrand, jnp.log(k)))

    def primordial_amplitude(self):
        r"""$A_s$ itself: given, or the one that gives $\sigma_8$, with the growth outside the horizon where $A_s$ is
        defined (`backends.growth.ode.superhorizon_growth_today`)."""
        if self.A_s is not None or self.emulated_linear_power:
            return self.amplitude()
        return self.amplitude() / self._superhorizon_factor() ** 2

    def _superhorizon_factor(self):
        """The growth today outside the horizon over that inside, D_k->0(1) / D(1): a correction of the radiation era
        (order a_eq), computed in the flat counterpart in general relativity, where curvature and mu, which act late,
        leave it alone (and where CCL's mu-Sigma convention, P_GR (D_MG / D_GR)^2, holds)."""
        reference = self if self.is_flat() and self.mg_parametrization is None else self._with(
            Omega_k=0.0, mg_parametrization=None)
        return growth_ode.superhorizon_growth_today(reference.expansion) / reference._growth(jnp.zeros(1))[0]

    def amplitude(self):
        r"""The primordial amplitude: $A_s$ if given, otherwise the one that gives $\sigma_8$.

        Notes:
            As $P \propto A_s$,

            $$
            A_s = \left[\frac{\sigma_8}{\sigma(8\,h^{-1}\mathrm{Mpc};\ A_s = 1)}\right]^2.
            $$

            For an emulated linear spectrum, which takes $\sigma_8$ or $A_s$ as an input, it is one.
        """
        if self.emulated_linear_power:
            return jnp.asarray(1.0 if self.A_s is None else self.A_s)
        if self.A_s is not None:
            return self.A_s
        return (self.sigma8 / self.sigma_r(SIGMA8.radius / self.h, 1.0)) ** 2

    def _linear_power(self, k, z):
        """The linear P(k, z) of `matter`, shape (n_z, *k.shape)."""
        return self._power(k, z, self.amplitude())

    def _nonlinear_power(self, k, z):
        """The nonlinear P(k, z) of `matter`, shape (n_z, *k.shape)."""
        if callable(self.matter_power_spectrum):                 # an emulator, or any spectrum (k, a, cosmo)
            return of_scale_factors(self.matter_power_spectrum, self, k, 1 / (1 + jnp.atleast_1d(z)))
        return halofit.nonlinear_power(self, k, z)

    def with_matter(self, matter):
        r"""The same cosmology for another spectrum, at the same primordial amplitude.

        So $\sigma_8$ keeps referring to the spectrum it was given for.

        Args:
            matter: `"cb"` or `"total"`.

        Returns:
            A Cosmology. Without massive neutrinos, or with an emulated spectrum (whose inputs are kept), only
            `matter` changes.
        """
        if matter == self.matter:
            return self
        if not self.n_massive_nu or self.emulated_linear_power or callable(self.matter_power_spectrum):
            return self._with(matter=matter)
        return self._with(matter=matter, sigma8=None, A_s=self.primordial_amplitude())

    def _with(self, **changes):
        """The same cosmology with some fields changed, the others (the species counted, a list of masses) as they
        are: a copy, which does not run the constructor again (under jit its values are traced)."""
        new = copy.copy(self)
        for name, value in changes.items():
            object.__setattr__(new, name, value)
        return new
