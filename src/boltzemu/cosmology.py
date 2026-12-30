r"""The Cosmology object: its parameters, the choice of backends, and the linear power spectrum built from them.

$$
P(k, z) = \frac{8\pi^2}{25} \frac{A_s}{\Omega_m^2 H_0^4} \left(\frac{k}{k_\mathrm{pivot}}\right)^{n_s - 1}
k\, T^2(k, z)\, D^2(z).
$$
"""

import copy
from typing import Callable, NamedTuple, Optional, Union

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from boltzemu import shapes
from boltzemu.backends.growth import ode as growth_ode
from boltzemu.backends.nonlinear import halofit, hmcode
from boltzemu.backends.transfer import bbks, eisenstein_hu, emulator as transfer_emulator
from boltzemu.background import (
    Expansion,
    TabulatedExpansion,
    joined,
    massive_weight,
    massless_species,
    photon_density,
    radiation_density,
    tabulated,
)
from boltzemu.constants import HMCODE, PHYSICS, SIGMA8
from boltzemu.modified_gravity import MuSigmaMG
from boltzemu.neutrinos import HIERARCHIES, MASS_SPLITS, from_list, massive_species, minimum_sum, nu_masses

# what the growth equation does not depend on: a copy that changes only these keeps the solution (`solve_growth`)
_NOT_IN_THE_GROWTH = frozenset({"sigma8", "A_s", "n_s", "matter", "transfer_function", "matter_power_spectrum"})


class _SolvedGrowth(NamedTuple):
    """What `Cosmology.solve_growth` keeps."""

    trajectory: jax.Array  # D and dD/dln a (`backends.growth.ode.solve`)
    superhorizon_factor: Optional[jax.Array]  # `Cosmology._superhorizon_factor`, where the amplitude needs it
    amplitude: Optional[jax.Array] = None  # `Cosmology.amplitude`, forgotten by a copy with another spectrum


# ------------------------------------------------------------------------------------------------------------
# spectra called without jax.jit: compiled here, as one function for every cosmology of the same options

# the values that choose the calculation (no neutrino mass, w0 = -1, a flat universe, ...): part of the options
_CHOOSES = {"m_nu": 0.0, "w0": -1.0, "wa": 0.0, "Omega_k": 0.0, "Neff": PHYSICS.n_eff, "T_CMB": PHYSICS.t_cmb}
# the parameters a compiled spectrum takes as arguments, those of _CHOOSES at any other value
_VARIED = ("omega_cdm", "omega_b", "h", "n_s", "sigma8", "A_s", "HMCode_logT_AGN", *_CHOOSES)
# the options of an ordinary cosmology: any other is computed piece by piece, with its values known all along
_ORDINARY = {
    "T_ncdm": PHYSICS.neutrino_temperature_ratio,
    **dict.fromkeys(
        ("Omega_g", "masses", "mg_parametrization", "baryonic_effects", "background_table", "growth_table")
    ),
}


def _known_numbers(*values):
    return not any(isinstance(leaf, jax.core.Tracer) for leaf in jax.tree_util.tree_leaves(values))


def _is_ordinary(cosmo):
    """True if the spectra of cosmo can be compiled as one function: numbers known now, `_ORDINARY` options and the
    transfer function of CLASS's emulators."""
    if not isinstance(cosmo.matter_power_spectrum, str) or not _known_numbers(cosmo):
        return False
    if any(np.ndim(getattr(cosmo, name)) for name in _VARIED if getattr(cosmo, name) is not None):
        return False
    for name, usual in _ORDINARY.items():
        value = getattr(cosmo, name)
        if value is not usual and (value is None or usual is None or np.ndim(value) or float(value) != usual):
            return False
    transfer = cosmo.transfer_function
    return transfer == "emulator" or isinstance(transfer, transfer_emulator.TransferEmulators)


@eqx.filter_jit
def _compiled_power(cosmo, k, z, nonlinear, n_nodes):
    return cosmo._nonlinear_power(k, z, n_nodes) if nonlinear else cosmo._linear_power(k, z)


def _power_without_jit(cosmo, k, z, nonlinear):
    """The spectrum of an ordinary cosmology, from the compiled function of its options. A cosmology outside the
    emulator's box is refused first, by name and value, as its numbers are known here."""
    transfer = cosmo.transfer_function
    (transfer_emulator.DEFAULT if transfer == "emulator" else transfer).check(cosmo, z)
    varied = {}
    for name in _VARIED:
        value = getattr(cosmo, name)
        if value is not None and not (name in _CHOOSES and float(value) == _CHOOSES[name]):
            varied[name] = jnp.asarray(value, dtype=float)
    # the other numbers as Python floats: options, compared by value
    fixed = {name: usual for name, usual in _CHOOSES.items() if name not in varied}
    options = {name: usual for name, usual in _ORDINARY.items() if usual is not None}
    many = nonlinear and cosmo.uses_hmcode and len(z) > HMCODE.direct_redshifts
    n_nodes = hmcode.redshift_nodes(z) if many else None  # counted from the redshifts, unknown once compiled
    return _compiled_power(cosmo._with(**varied, **fixed, **options), k, z, nonlinear, n_nodes)


# every backend is JAX, so jit, vmap and grad apply; CLASS itself is the reference (backends.class_runs: training
# data, tests and notebooks), never a backend
def of_scale_factors(power, cosmo, k: ArrayLike, a: ArrayLike):
    """A function (k, a, cosmo) with CCL's shapes, with a leading axis of scale factors always: (n_a, *k.shape)."""
    a = jnp.atleast_1d(jnp.asarray(a, dtype=float))
    k = jnp.asarray(k, dtype=float)
    return jnp.reshape(power(k, a, cosmo), a.shape + k.shape)


def _redshift(a):
    """The redshifts of scale factors, with a leading axis always."""
    return 1 / jnp.atleast_1d(jnp.asarray(a, dtype=float)) - 1


NONLINEAR_BACKENDS = ("halofit", "hmcode2020", "linear")
TRANSFER_BACKENDS = {
    "eisenstein_hu": eisenstein_hu.transfer,
    "eisenstein_hu_nowiggles": eisenstein_hu.transfer_no_wiggle,
    "bbks": bbks.transfer,
    "emulator": transfer_emulator.transfer,
}


def top_hat(x):
    r"""The Fourier transform of a spherical top hat:

    $$
    W(x) = \frac{3(\sin x - x\cos x)}{x^3}.
    $$
    """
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
    - `transfer_function="eisenstein_hu"`, `"eisenstein_hu_nowiggles"`, `"bbks"` (CCL's analytic fits): ΛCDM with
      massless neutrinos and the standard $N_\mathrm{eff}$, any $\Omega_k$ and $T_\mathrm{CMB}$.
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
        transfer_function: Transfer backend, CCL's name: `"emulator"` (the default, as CCL defaults to a Boltzmann
            code), `"eisenstein_hu"`, `"eisenstein_hu_nowiggles"` or `"bbks"` (analytic fits, as CCL's), a set's family
            of emulators, an emulator of the linear $P$ itself, or a function `(k, a, cosmo) -> T`, as CCL's spectra are
            called.
        matter: The spectrum: `"total"` (the default, all matter, as in CCL) or `"cb"` (cold dark matter and baryons,
            what galaxies trace below the neutrinos' free-streaming length). It is the spectrum of `sigma8`, of
            `linear_matter_power` and `nonlin_matter_power`, of the halo model and of galaxy clustering in
            `angular_cl`; lensing always uses all matter.
        matter_power_spectrum: The nonlinear spectrum: `"halofit"`; `"linear"` (the linear spectrum, as CCL's);
            `"hmcode2020"`, HMcode-2020 computed here, in JAX, on the cosmology's linear spectrum
            (`backends.nonlinear.hmcode`; CCL's `"camb"` runs CAMB, which boltzemu does not, and is refused), its
            version and feedback in `extra_parameters`; an emulator of it; or any spectrum `(k, a, cosmo) -> P` (a
            `Pk2D`, as in CCL).
        mg_parametrization: $\mu$-$\Sigma$ modified gravity (`bp.MuSigmaMG`).
        Omega_k: Curvature today, $\Omega_k = -K/H_0^2$, positive for an open universe.
        Neff: Effective number of neutrino species, the massive ones included (CCL's name).
        T_CMB: CMB temperature today, K.
        T_ncdm: Temperature of the massive neutrinos, in units of `T_CMB` (CCL's name): 0.71637 by default, the value
            of three species sharing $N_\mathrm{eff} = 3.044$ (CCL's default is 0.71611). Each massive species counts
            for $(T_\mathrm{ncdm}/T_0)^4$ in `Neff`, $T_0 = (4/11)^{1/3}$, and the massless ones make up the rest,
            which may not be negative (CCL's rule).
        mass_split: How $\sum m_\nu$ is shared, as CCL's `mass_split`: `"normal"` (the default) or `"inverted"`
            (three masses with the measured splittings), `"equal"` (three equal masses) or `"single"` (one massive
            species); `"list"` when `m_nu` is a list of masses (also given as `m_nu=[m1, m2, m3]` alone).
        masses: The masses of a list (`mass_split="list"`), in eV; `None` otherwise (not an argument: set from
            `m_nu`). A list that is one of the named splits for its sum becomes that split.
        baryonic_effects: A baryon model (`bp.baryons.VanDaalen19`, `Schneider15`), as CCL's `baryonic_effects`:
            `nonlin_matter_power`, and everything built on it, carries its boost. Its parameters stay differentiable.
        Omega_g: The photon density today, as CCL's `Omega_g`, in place of the one from `T_CMB`; the dark energy takes
            up the difference, so the densities still add up to one. It changes the background only: the emulators,
            which know the early universe of `T_CMB`, refuse a value that differs from it.
        extra_parameters: CCL's dictionary of extra settings, with CCL's keys under `"hmcode2020"` in place of
            `"camb"`: `{"hmcode2020": {"halofit_version": "mead2020"` or `"mead2020_feedback", "HMCode_logT_AGN":
            7.8}}`, read with `matter_power_spectrum="hmcode2020"`; any other key is refused.
        HMCode_logT_AGN: $\log_{10} T_\mathrm{AGN}$ of HMcode-2020's feedback (7.8 by default), from
            `extra_parameters` or given here: a number of the cosmology, so it can be differentiated.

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

    Examples:
        >>> import boltzemu as bp
        >>> cosmo = bp.Cosmology(
        ...     omega_cdm=0.12, omega_b=0.0224, h=0.67, n_s=0.965, sigma8=0.81
        ... )
        >>> # Mpc^3, at k = 0.1 Mpc^-1 today
        >>> print(f"{float(cosmo.linear_matter_power(0.1, 1.0)):.1f}")
        10496.1
        >>> cosmo["h"], cosmo.matter
        (0.67, 'total')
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
    transfer_function: Union[str, Callable] = eqx.field(static=True, default="emulator")
    matter: str = eqx.field(static=True, default="total")
    matter_power_spectrum: Union[str, Callable] = eqx.field(static=True, default="halofit")
    mg_parametrization: Optional[MuSigmaMG] = None
    Omega_k: float = 0.0
    Neff: float = PHYSICS.n_eff
    T_CMB: float = PHYSICS.t_cmb
    T_ncdm: float = PHYSICS.neutrino_temperature_ratio
    mass_split: str = eqx.field(static=True, default="normal")
    masses: Optional[jax.Array] = None
    baryonic_effects: Optional[eqx.Module] = None
    Omega_g: Optional[float] = None
    extra_parameters: Optional[tuple] = eqx.field(static=True, default=None)
    HMCode_logT_AGN: Optional[float] = None
    background_table: Optional[eqx.Module] = None  # CCL's CosmologyCalculator(background=...)
    growth_table: Optional[eqx.Module] = None  # CCL's CosmologyCalculator(growth=...)

    def __init__(
        self,
        omega_cdm=None,
        omega_b=None,
        h=None,
        n_s=None,
        sigma8=None,
        A_s=None,
        m_nu=0.0,
        w0=-1.0,
        wa=0.0,
        transfer_function="emulator",
        matter="total",
        *,
        matter_power_spectrum="halofit",
        mg_parametrization=None,
        Omega_c=None,
        Omega_b=None,
        Omega_k=0.0,
        Neff=PHYSICS.n_eff,
        T_CMB=PHYSICS.t_cmb,
        mass_split="normal",
        T_ncdm=PHYSICS.neutrino_temperature_ratio,
        baryonic_effects=None,
        Omega_g=None,
        extra_parameters=None,
        HMCode_logT_AGN=None,
        background_table=None,
        growth_table=None,
    ):
        """Build a cosmology; the arguments are the attributes (see the class), with CCL's `Omega_c` and `Omega_b`
        accepted in place of `omega_cdm` and `omega_b`. `background_table` and `growth_table` are CCL's tabulated
        background and growth (`CosmologyCalculator`)."""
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
        if np.ndim(m_nu) > 0:  # CCL's list of masses
            m_nu, mass_split, masses = from_list(m_nu, mass_split)
        elif mass_split == "list":
            raise ValueError('mass_split="list" needs m_nu to be a list of masses, as in CCL')
        self.m_nu, self.w0, self.wa, self.masses = m_nu, w0, wa, masses
        self.Omega_k, self.Neff, self.T_CMB, self.mass_split = Omega_k, Neff, T_CMB, mass_split
        self.T_ncdm = T_ncdm
        self.baryonic_effects, self.Omega_g = baryonic_effects, Omega_g
        given = dict((extra_parameters or {}).get("hmcode2020", {}))
        self.HMCode_logT_AGN = given.get("HMCode_logT_AGN") if HMCode_logT_AGN is None else HMCode_logT_AGN
        self.extra_parameters = hmcode.frozen_extra_parameters(extra_parameters)
        self.n_massive_nu = len(masses) if masses is not None else massive_species(m_nu, mass_split)
        if isinstance(transfer_function, str) and transfer_function == "boltzmann_class":
            transfer_function = "emulator"  # CCL's CLASS: boltzemu's emulator of CLASS
        self.transfer_function, self.matter = transfer_function, matter
        self.matter_power_spectrum, self.mg_parametrization = matter_power_spectrum, mg_parametrization
        self.background_table, self.growth_table = background_table, growth_table

    def __check_init__(self):
        self._check_backends()
        if (self.sigma8 is None) == (self.A_s is None):
            raise ValueError("give exactly one of sigma8 or A_s")
        self._check_neutrinos()
        self._check_modified_gravity()

    def _check_backends(self):
        if isinstance(self.transfer_function, str) and self.transfer_function.startswith("boltzmann_"):
            raise ValueError(
                f'transfer_function="{self.transfer_function}" runs a Boltzmann code in CCL; boltzemu '
                'runs none, and emulates CLASS instead: transfer_function="emulator" (the default), or '
                'CCL\'s "boltzmann_class", which means the same'
            )
        if not callable(self.transfer_function) and self.transfer_function not in TRANSFER_BACKENDS:
            raise ValueError(
                f"transfer_function must be one of {tuple(TRANSFER_BACKENDS)}, or a function (k, a, cosmo) -> T"
            )
        if isinstance(self.matter_power_spectrum, str) and self.matter_power_spectrum == "camb":
            raise ValueError(f"matter_power_spectrum: {hmcode.NOT_CAMB}")
        if not callable(self.matter_power_spectrum) and self.matter_power_spectrum not in NONLINEAR_BACKENDS:
            raise ValueError(
                f"matter_power_spectrum must be one of {NONLINEAR_BACKENDS} or a function "
                "`(k, a, cosmo) -> P`, such as an emulator of the nonlinear spectrum"
            )
        if self.uses_hmcode and self.hmcode_version not in hmcode.VERSIONS:
            raise ValueError(
                f'extra_parameters["hmcode2020"]["halofit_version"] must be one of {hmcode.VERSIONS} for HMcode-2020'
            )
        if self.matter not in ("cb", "total"):
            raise ValueError('matter must be "cb" (cold dark matter and baryons) or "total"')

    def _check_neutrinos(self):
        if self.mass_split not in MASS_SPLITS:
            raise ValueError(f"mass_split must be one of {MASS_SPLITS}")
        concrete = not any(isinstance(v, jax.core.Tracer) for v in (self.Neff, self.T_ncdm))
        if (
            concrete
            and self.n_massive_nu
            and massless_species(float(self.Neff), self.n_massive_nu, float(self.T_ncdm)) < -1e-10
        ):
            raise ValueError(
                f"Neff = {float(self.Neff)} is below what {self.n_massive_nu} massive species at "
                f"T_ncdm = {float(self.T_ncdm)} carry ({self.n_massive_nu} x "
                f"{float(massive_weight(float(self.T_ncdm))):.4f}): an unphysical Neff and m_nu "
                "combination, as CCL says; lower T_ncdm or raise Neff"
            )
        if isinstance(self.m_nu, jax.core.Tracer):  # traced: its value is unknown here
            return
        if self.mass_split in HIERARCHIES and 0 < float(self.m_nu) < minimum_sum(self.mass_split):
            raise ValueError(
                f"m_nu = {float(self.m_nu)} eV is below the smallest sum the {self.mass_split} hierarchy "
                f"allows, {minimum_sum(self.mass_split):.4f} eV"
            )

    def _check_modified_gravity(self):
        if self.mg_parametrization is None:
            return
        if not isinstance(self.mg_parametrization, MuSigmaMG):
            raise ValueError("mg_parametrization must be None or a MuSigmaMG")
        if not self.mg_parametrization.changes_growth():
            return
        if self.emulated_linear_power or callable(self.matter_power_spectrum) or self.uses_hmcode:
            raise ValueError(
                "an emulator of P(k, z) itself, or HMcode-2020, does not know mu_0: use an emulator of "
                "the transfer function (transfer_function='emulator') and halofit"
            )

    def is_lcdm(self):
        r"""True for ΛCDM with massless neutrinos and $N_\mathrm{eff} = 3.044$, what every backend supports (with any
        curvature).
        """
        if self.n_massive_nu or isinstance(self.Neff, jax.core.Tracer) or float(self.Neff) != PHYSICS.n_eff:
            return False
        values = (self.w0, self.wa)
        if any(isinstance(v, jax.core.Tracer) for v in values):
            return True  # unknown inside jit; checked outside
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
            raise NotImplementedError(
                f"the {backend} backend supports only LCDM with massless neutrinos "
                "(m_nu = 0, w0 = -1, wa = 0, Neff = 3.044)"
            )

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
        radiation = radiation_density(self.h, self.n_massive_nu, self.Neff, self.T_CMB, self.T_ncdm)
        if self.Omega_g is None:
            return radiation
        return radiation - photon_density(self.T_CMB) / self.h**2 + self.Omega_g  # CCL's Omega_g: the photons'

    @property
    def extra(self):
        """`extra_parameters` as CCL's dictionary."""
        return {} if self.extra_parameters is None else {key: dict(value) for key, value in self.extra_parameters}

    @property
    def expansion(self):
        """The background expansion history (`boltzemu.background.Expansion`)."""
        if self.masses is not None:
            masses = self.masses
        elif self.mass_split in HIERARCHIES and self.n_massive_nu:
            masses = nu_masses(m_nu=jnp.asarray(self.m_nu, dtype=float), mass_split=self.mass_split)
        else:
            masses = None
        arguments = dict(
            omega_cb=self.omega_m,
            omega_r=self.omega_r,
            h=self.h,
            m_nu=self.m_nu,
            w0=self.w0,
            wa=self.wa,
            n_massive=self.n_massive_nu,
            mu_0=0.0 if self.mg_parametrization is None else self.mg_parametrization.mu_0,
            omega_k=self.Omega_k,
            n_eff=self.Neff,
            t_cmb=self.T_CMB,
            masses=masses,
            t_ncdm=self.T_ncdm,
        )
        if self.background_table is not None:
            return TabulatedExpansion(**arguments, table=self.background_table)
        return Expansion(**arguments)

    def lensing_strength(self, a: ArrayLike):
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

    def linear_matter_power(self, k: ArrayLike, a: ArrayLike):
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
        return shapes.of_a(self._linear_power(k, _redshift(a)), a)

    def nonlin_matter_power(self, k: ArrayLike, a: ArrayLike):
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
        return shapes.of_a(self._nonlinear_power(k, _redshift(a)), a)

    def growth_factor(self, a: ArrayLike):
        r"""The growth factor normalised today, $D(a)/D(1)$: CCL's `growth_factor`.

        boltzemu has one growth factor, CCL's: with massive neutrinos they cluster with the rest of the matter,
        $\tfrac{3}{2}\Omega_\mathrm{m}(a)$ sourcing the growth equation, neutrinos included. The dependence of the
        growth on scale lives in the emulated transfer function $T(k, z)$.

        Args:
            a: Scale factors (a number or an array).

        Returns:
            $D(a)/D(1)$, shaped like `a`.
        """
        return shapes.of_a(self._growth(_redshift(a)) / self._growth(jnp.zeros(1))[0], a)

    def growth_factor_unnorm(self, a: ArrayLike):
        r"""CCL's `growth_factor_unnorm`: the growth factor with CCL's normalisation, $D = a$ at $a = 10^{-6}$ with
        the initial conditions of matter domination (`backends.growth.ode.ccl_normalisation`); with a `GrowthTable`,
        the table's own.

        Args:
            a: Scale factors (a number or an array).

        Returns:
            $D(a)$, shaped like `a`.
        """
        growth = self._growth(_redshift(a))
        if self.growth_table is None:
            growth = growth * growth_ode.ccl_normalisation(self)
        return shapes.of_a(growth, a)

    def growth_rate(self, a: ArrayLike):
        r"""The growth rate $f(a) = d\ln D / d\ln a$, CCL's `growth_rate`, by automatic differentiation of the growth
        equation.

        Args:
            a: Scale factors (a number or an array).

        Returns:
            $f(a)$, shaped like `a`.
        """

        def log_d(ln_a):
            return jnp.log(self._growth(jnp.atleast_1d(jnp.exp(-ln_a) - 1))[0])

        a_flat = jnp.atleast_1d(jnp.asarray(a, dtype=float))
        rate = jax.vmap(jax.grad(log_d))(jnp.log(a_flat))
        if self.growth_table is not None:  # CCL's: the table's f
            table = self.growth_table
            inside = tabulated(table.a, table.growth_rate, a_flat)
            rate = jnp.where(a_flat < table.a[0], rate, inside)
        return shapes.of_a(rate, a)

    def transfer(self, k: ArrayLike, a: ArrayLike = 1.0):
        r"""The transfer function of the selected backend (CCL has no counterpart).

        Only the emulator depends on $a$ (it includes CLASS's scale-dependent growth near the horizon); the other
        backends return the same $T(k)$ at every time.

        Args:
            k: Wavenumbers, $\mathrm{Mpc}^{-1}$ (any shape).
            a: Scale factors (a number or an array).

        Returns:
            $T(k, a)$, shaped as `linear_matter_power`.
        """
        return shapes.of_a(self._transfer(k, _redshift(a)), a)

    # --------------------------------------------------------------------------------------------------------
    # the same, of the redshift, with a leading axis always: what the backends and the CCL port use

    def _transfer(self, k, z=0.0):
        """T(k, z) of shape (n_z, *k.shape)."""
        if self.emulated_linear_power:
            raise ValueError(
                "transfer_function= is an emulator of the linear P(k, z) itself: there is no separate T(k)"
            )
        z = jnp.atleast_1d(jnp.asarray(z, dtype=float))
        k = jnp.asarray(k, dtype=float)
        if callable(self.transfer_function):  # one's own, as CCL's: (k, a, cosmo)
            values = self.transfer_function(k, 1 / (1 + z), self)
            return jnp.broadcast_to(values, (len(z),) + k.shape)  # one independent of time is k-shaped
        if self.transfer_function == "emulator" or isinstance(
            self.transfer_function, transfer_emulator.TransferEmulators
        ):
            self._check_photons_for_emulators()
        if self.transfer_function == "emulator":
            return TRANSFER_BACKENDS["emulator"](self, k, z)
        return jnp.broadcast_to(TRANSFER_BACKENDS[self.transfer_function](self, k), (len(z),) + k.shape)

    def _growth(self, z):
        """D(z), CCL's growth (the massive neutrinos clustering with the rest of the matter), normalised to D = a deep
        in matter domination: the only growth factor of boltzemu, the one P(k, z) and the emulators' bookkeeping use.
        With a `GrowthTable`, the table's D (as CCL's growth_factor_unnorm), and the equation's before it, scaled to
        join it."""
        solved = self._solved
        trajectory = growth_ode.solve(self) if solved is None else solved.trajectory
        z = jnp.atleast_1d(jnp.asarray(z, dtype=float))
        if self.growth_table is None:
            return growth_ode.interpolated(trajectory, 1 / (1 + z))
        table = self.growth_table
        return joined(
            1 / (1 + z),
            table.a,
            table.growth_factor,
            lambda a: growth_ode.interpolated(trajectory, a).reshape(jnp.shape(a)),
        )

    @property
    def _solved(self):
        """The `_SolvedGrowth` of a copy made by `solve_growth`, or None."""
        return self.__dict__.get("_solved_growth")

    def solve_growth(self):
        r"""The same cosmology with its growth equation solved, once for all the spectra computed from it.

        The growth factor $D(a)$ depends on the background alone, and each spectrum needs it, as it needs the amplitude
        that gives $\sigma_8$. boltzemu's own functions compute the two once per call; this shares them between
        several calls in a function of one's own. The results are the same.

        The solution belongs to the copy returned, and JAX does not see it: a cosmology that goes through `jax.jit`,
        `jax.grad` or `jax.vmap` as an argument, or whose parameters are changed, solves its own equation again.

        Returns:
            A Cosmology.

        Examples:
            >>> import boltzemu as bp
            >>> cosmo = bp.Cosmology(
            ...     omega_cdm=0.12, omega_b=0.0224, h=0.67, n_s=0.965, sigma8=0.81
            ... )
            >>> cosmo = cosmo.solve_growth()
            >>> linear = cosmo.linear_matter_power(0.1, 1.0)
            >>> nonlinear = cosmo.nonlin_matter_power(0.1, 1.0)
        """
        if self._solved is not None:
            return self
        new = copy.copy(self)
        object.__setattr__(new, "_solved_growth", _SolvedGrowth(growth_ode.solve(self), None))
        if self.A_s is not None or self.n_massive_nu:  # `with_matter` goes through A_s with massive neutrinos
            solved = new._solved._replace(superhorizon_factor=new._superhorizon_factor())
            object.__setattr__(new, "_solved_growth", solved)
        if self.sigma8 is not None and not self.emulated_linear_power:
            object.__setattr__(new, "_solved_growth", new._solved._replace(amplitude=new.amplitude()))
        return new

    def _check_photons_for_emulators(self):
        """The emulators know the early universe of T_CMB: an Omega_g that differs from its photons is refused."""
        if self.Omega_g is None or any(isinstance(v, jax.core.Tracer) for v in (self.Omega_g, self.h, self.T_CMB)):
            return
        expected = float(photon_density(self.T_CMB) / self.h**2)
        if not np.isclose(float(self.Omega_g), expected, rtol=1e-8, atol=0):
            raise ValueError(
                f"Omega_g = {float(self.Omega_g):.6g} differs from the photons of T_CMB = "
                f"{float(self.T_CMB)} K ({expected:.6g}): the emulators know only the early universe of "
                "T_CMB; change T_CMB instead, or use Omega_g with a transfer function of your own"
            )

    def _power(self, k, z, A_s):
        # equation (1); an emulated linear spectrum is used as it is
        if self.emulated_linear_power:
            return of_scale_factors(self.transfer_function, self, k, 1 / (1 + jnp.atleast_1d(z)))
        k = jnp.asarray(k, dtype=float)
        z = jnp.atleast_1d(jnp.asarray(z, dtype=float))
        transfer = self._transfer(k, z)  # (n_z, *k.shape)
        if self.A_s is None:  # normalised by sigma8: the amplitude below would cancel
            growth = jnp.reshape(self._growth(z), (-1,) + (1,) * k.ndim)
        else:  # by A_s, defined outside the horizon: that mode's growth today
            growth = jnp.reshape(self._growth(z) * self._superhorizon_factor(), (-1,) + (1,) * k.ndim)
        prefactor = 8 * jnp.pi**2 / 25 * A_s / (self.omega_m**2 * self.H0**4)
        if not self.is_flat():  # the Poisson equation: (k^2 - 3 K) Phi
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
        k = jnp.asarray(SIGMA8.k_grid)  # 1/Mpc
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
        if self._solved is not None and self._solved.superhorizon_factor is not None:
            return self._solved.superhorizon_factor
        reference = (
            self
            if self.is_flat() and self.mg_parametrization is None
            else self._with(Omega_k=0.0, mg_parametrization=None)
        )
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
        if self._solved is not None and self._solved.amplitude is not None:
            return self._solved.amplitude
        return (self.sigma8 / self.sigma_r(SIGMA8.radius / self.h, 1.0)) ** 2

    def _linear_power(self, k, z):
        """The linear P(k, z) of `matter`, shape (n_z, *k.shape)."""
        k, z = jnp.asarray(k, dtype=float), jnp.atleast_1d(jnp.asarray(z, dtype=float))
        if _known_numbers(k, z) and _is_ordinary(self):
            return _power_without_jit(self, k, z, nonlinear=False)
        cosmo = self if self.emulated_linear_power else self.solve_growth()
        return cosmo._power(k, z, cosmo.amplitude())

    def _nonlinear_power(self, k, z, n_nodes=None):
        """The nonlinear P(k, z) of `matter`, shape (n_z, *k.shape), with the boost of `baryonic_effects` if any.
        n_nodes: HMcode's number of redshift nodes, where z is unknown (`_power_without_jit`)."""
        k, z = jnp.asarray(k, dtype=float), jnp.atleast_1d(jnp.asarray(z, dtype=float))
        if _known_numbers(k, z) and _is_ordinary(self):
            return _power_without_jit(self, k, z, nonlinear=True)
        if self._solved is None and not (self.emulated_linear_power or callable(self.matter_power_spectrum)):
            return self.solve_growth()._nonlinear_power(k, z, n_nodes)
        power = self._nonlinear_power_without_baryons(k, z, n_nodes)
        if self.baryonic_effects is None:
            return power
        return power * self.baryonic_effects._boost(self, k, z)

    @property
    def uses_hmcode(self):
        """True if the nonlinear spectrum is HMcode-2020 (`"hmcode2020"`)."""
        return isinstance(self.matter_power_spectrum, str) and self.matter_power_spectrum == "hmcode2020"

    @property
    def hmcode_version(self):
        """CCL's `halofit_version`: `"mead2020"` (the default) or `"mead2020_feedback"`."""
        return self.extra.get("hmcode2020", {}).get("halofit_version", "mead2020")

    def _nonlinear_power_without_baryons(self, k, z, n_nodes=None):
        """The nonlinear P(k, z) of `matter` before any baryonic effects, shape (n_z, *k.shape)."""
        if self.uses_hmcode:
            if self.matter != "total":
                raise NotImplementedError('HMcode-2020 gives the spectrum of all matter: use matter="total"')
            t_agn = HMCODE.log10_t_agn if self.HMCode_logT_AGN is None else self.HMCode_logT_AGN
            return hmcode.nonlinear_power(self, k, z, self.hmcode_version, t_agn, n_nodes)
        if callable(self.matter_power_spectrum):  # an emulator, or any spectrum (k, a, cosmo)
            return of_scale_factors(self.matter_power_spectrum, self, k, 1 / (1 + jnp.atleast_1d(z)))
        if self.matter_power_spectrum == "linear":
            return self._linear_power(k, z)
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
        cosmo = self.solve_growth()
        return cosmo._with(matter=matter, sigma8=None, A_s=cosmo.primordial_amplitude())

    def _with(self, **changes):
        """The same cosmology with some fields changed, the others (the species counted, a list of masses) as they
        are: a copy, which does not run the constructor again (under jit its values are traced). It keeps the solution
        of `solve_growth` if none of the changes matters to the growth."""
        new = copy.copy(self)
        if not _NOT_IN_THE_GROWTH.issuperset(changes):
            new.__dict__.pop("_solved_growth", None)
        elif new._solved is not None and not changes.keys() <= {"matter_power_spectrum"}:
            object.__setattr__(new, "_solved_growth", new._solved._replace(amplitude=None))
        for name, value in changes.items():
            object.__setattr__(new, name, value)
        return new
