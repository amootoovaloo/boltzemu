r"""Mass definitions, the densities of the halos' matter, $\sigma(M)$ and the collapse threshold (see the `halos`
package docstring).
"""

import re
from typing import Union

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from boltzemu.constants import HALOS, PHYSICS, SIGMA8
from boltzemu.jaxccl import distances, power

# ------------------------------------------------------------------------------------------------------------
# the base of the ingredients


class HMIngredients(eqx.Module):
    """The base of the ingredients of the halo model (CCL's `HMIngredients`): `MassFunc`, `HaloBias` and
    `Concentration`. `from_name` and `create_instance` are CCL's: a model's class from its name (`"Tinker08"`, the
    class attribute `name`), and an instance from a name, a class or an instance. As in CCL, a model refuses a mass
    definition it is not defined for (`_check_mass_def_strict`), unless `mass_def_strict=False`."""

    _mass_def_strict_always = False  # CCL's: True where no mass definition but the model's own will do

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        for prefix in ("MassFunc", "HaloBias", "Concentration"):  # CCL's name of the model, "Tinker08"
            if cls.__name__.startswith(prefix) and cls.__name__ != prefix:
                cls.name = cls.__name__[len(prefix) :]

    def _check_mass_def_strict(self, mass_def):
        """CCL's: True if the model is not defined for `mass_def` (any definition will do by default)."""
        return False

    def __check_init__(self):
        mass_def = getattr(self, "mass_def", None)
        if not isinstance(mass_def, MassDef) or not self._check_mass_def_strict(mass_def):
            return
        message = f"{type(self).__name__} is not defined for {mass_def.name} masses"
        if self._mass_def_strict_always:
            raise ValueError(f"{message} and this requirement cannot be relaxed.")
        if getattr(self, "mass_def_strict", True):
            raise ValueError(f"{message}. To relax this check set `mass_def_strict=False`.")

    @classmethod
    def _registry(cls):
        names, stack = {}, list(cls.__subclasses__())
        while stack:
            sub = stack.pop()
            stack.extend(sub.__subclasses__())
            for prefix in ("MassFunc", "HaloBias", "Concentration"):
                if sub.__name__.startswith(prefix) and sub.__name__ != prefix:
                    names[sub.__name__[len(prefix) :]] = sub
        return names

    @classmethod
    def from_name(cls, name):
        """CCL's: the class of the model called `name` (such as `"Tinker08"` for `MassFuncTinker08`)."""
        registry = cls._registry()
        if name not in registry:
            raise KeyError(f"no {cls.__name__} called {name!r}; known: {sorted(registry)}")
        return registry[name]

    @classmethod
    def create_instance(cls, input_, **kwargs):
        """CCL's: an instance from a name, a class or an instance (returned as it is)."""
        if isinstance(input_, HMIngredients):
            return input_
        if isinstance(input_, str):
            input_ = cls.from_name(input_)
        return input_(**kwargs)


# ------------------------------------------------------------------------------------------------------------
# densities of the halos' matter


def _omega_m0(cosmo):
    """Omega_m today of cosmo.matter: cold dark matter and baryons, plus the massive neutrinos for `"total"`."""
    if cosmo.matter == "total" and cosmo.n_massive_nu:
        return cosmo.omega_m + cosmo.expansion.omega_nu(1.0)
    return cosmo.omega_m


def rho_m(cosmo):
    r"""The comoving matter density today, $\bar\rho_m$, in $M_\odot\,\mathrm{Mpc}^{-3}$."""
    return PHYSICS.rho_critical_h2 * cosmo.h**2 * _omega_m0(cosmo)


def omega_m_of_a(cosmo, a):
    r"""$\Omega_m(a)$ of `cosmo.matter`."""
    if cosmo.matter == "total" and cosmo.n_massive_nu:
        return cosmo.expansion.omega_matter_of_a(a)
    return cosmo.expansion.omega_cb_of_a(a)


# ------------------------------------------------------------------------------------------------------------
# mass definitions


class MassDef(eqx.Module):
    r"""A mass definition.

    A spherical overdensity, $\Delta$ times the critical or the matter density (`"critical"` or `"matter"`), or
    $\Delta$ = `"vir"` (Bryan & Norman 1998); or friends-of-friends masses ($\Delta$ = `"fof"`), which have no
    overdensity and serve only to label mass functions fitted to them.
    """

    delta: Union[float, str] = eqx.field(static=True)
    rho_type: str = eqx.field(static=True)

    def __init__(self, Delta=None, rho_type="critical", *, delta=None):
        """CCL's arguments, `MassDef(Delta, rho_type)` (also `delta=`)."""
        self.delta = Delta if delta is None else delta
        self.rho_type = rho_type

    @classmethod
    def from_name(cls, name):
        """CCL's: a mass definition from its name, such as `"200m"`, `"500c"`, `"vir"` or `"fof"`."""
        return _mass_def(name)

    @classmethod
    def create_instance(cls, input_):
        """CCL's: a mass definition from itself or its name."""
        return _mass_def(input_)

    @classmethod
    def from_specs(cls, mass_def=None, *, mass_function=None, halo_bias=None, concentration=None):
        """CCL's: the mass definition given (or that of the ingredients), checking that the ingredients agree."""
        defs = [x.mass_def for x in (mass_function, halo_bias, concentration) if x is not None]
        chosen = _mass_def(mass_def) if mass_def is not None else (defs[0] if defs else None)
        if chosen is not None and any(d.name != chosen.name for d in defs):
            raise ValueError("the halo-model ingredients use different mass definitions")
        return chosen

    def __eq__(self, other):
        """Equal to another with the same overdensity and density, or to its name, as in CCL.

        `MassDef200m == "200m"` is true.
        """
        if isinstance(other, str):
            return self.name == other
        return isinstance(other, MassDef) and (self.delta, self.rho_type) == (other.delta, other.rho_type)

    def __hash__(self):
        return hash((self.delta, self.rho_type))

    def get_Delta(self, cosmo, a):
        r"""CCL's name for `get_delta`: $\Delta$ with respect to this definition's density."""
        return self.get_delta(cosmo, a)

    def get_Delta_vir(self, cosmo, a):
        r"""CCL's name for `get_delta_vir`."""
        return self.get_delta_vir(cosmo, a)

    def __check_init__(self):
        if self.rho_type not in ("critical", "matter"):
            raise ValueError("rho_type must be 'critical' or 'matter'")
        if isinstance(self.delta, str) and self.delta not in ("vir", "fof"):
            raise ValueError("delta must be a number, 'vir' or 'fof'")

    @property
    def name(self):
        return self.delta if isinstance(self.delta, str) else f"{int(self.delta)}{self.rho_type[0]}"

    def get_delta_vir(self, cosmo, a):
        r"""Bryan & Norman's (1998) virial overdensity, with respect to this definition's density."""
        om = omega_m_of_a(cosmo, a)
        x = om - 1
        delta = 18 * np.pi**2 + 82 * x - 39 * x**2
        return delta / om if self.rho_type == "matter" else delta

    def get_delta(self, cosmo, a):
        r"""$\Delta$ with respect to this definition's density."""
        if self.delta == "fof":
            raise ValueError("friends-of-friends masses have no overdensity")
        if self.delta == "vir":
            return self.get_delta_vir(cosmo, a)
        return self.delta

    def delta_m(self, cosmo, a):
        r"""$\Delta$ with respect to the matter density at $a$."""
        delta = self.get_delta(cosmo, a)
        return delta if self.rho_type == "matter" else delta / omega_m_of_a(cosmo, a)

    def density(self, cosmo, a):
        r"""The reference density at $a$, physical, in $M_\odot\,\mathrm{Mpc}^{-3}$."""
        if self.rho_type == "critical":
            return PHYSICS.rho_critical_h2 * cosmo.h**2 * cosmo.expansion.hubble_ratio(a) ** 2
        return rho_m(cosmo) * a**-3

    def get_radius(self, cosmo, M, a):
        r"""The physical radius (Mpc) that encloses a mass $M$ ($M_\odot$) at $a$."""
        return (jnp.asarray(M) / (4 / 3 * np.pi * self.get_delta(cosmo, a) * self.density(cosmo, a))) ** (1 / 3)

    def get_mass(self, cosmo, R, a):
        r"""The mass ($M_\odot$) within a physical radius $R$ (Mpc) at $a$."""
        return 4 / 3 * np.pi * self.get_delta(cosmo, a) * self.density(cosmo, a) * jnp.asarray(R) ** 3


MassDef200m = MassDef(200.0, "matter")
MassDef200c = MassDef(200.0, "critical")
MassDef500c = MassDef(500.0, "critical")
MassDefVir = MassDef("vir", "critical")
MassDefFof = MassDef("fof", "matter")


def _mass_def(value):
    """A MassDef from itself or a name (`"200m"`, `"200c"`, `"500c"`, `"vir"`)."""
    if isinstance(value, MassDef):
        return value
    names = {"200m": MassDef200m, "200c": MassDef200c, "500c": MassDef500c, "vir": MassDefVir, "fof": MassDefFof}
    if value in names:
        return names[value]

    match = re.fullmatch(r"(\d+(?:\.\d+)?)([mc])", str(value))  # any "<Delta>m" or "<Delta>c", as CCL
    if match is None:
        raise ValueError(
            f"unknown mass definition {value!r}; use one of {tuple(names)}, '<Delta>m', '<Delta>c' or a MassDef"
        )
    return MassDef(float(match.group(1)), "matter" if match.group(2) == "m" else "critical")


# ------------------------------------------------------------------------------------------------------------
# sigma(M)


def lagrangian_radius(cosmo, m):
    r"""The Lagrangian radius in comoving Mpc:

    $$
    R = \left(\frac{3m}{4\pi\bar\rho_m}\right)^{1/3}.
    $$
    """
    return (3 * jnp.asarray(m) / (4 * np.pi * rho_m(cosmo))) ** (1 / 3)


def mass2radius_lagrangian(cosmo, M):
    r"""CCL's name for `lagrangian_radius`: the radius in comoving Mpc, for $M$ in $M_\odot$.

    $$
    R = \left(\frac{3M}{4\pi\bar\rho_m}\right)^{1/3}.
    $$

    $\bar\rho_m$ is that of `cosmo.matter`; CCL's includes the massive neutrinos (`matter="total"`).
    """
    return lagrangian_radius(cosmo, M)


# the wavenumbers of sigma(M): coarser than sigma8's, as the halo model needs (HALOS.sigma_n_k)
_SIGMA_K = np.logspace(np.log10(SIGMA8.k_min), np.log10(SIGMA8.k_max), HALOS.sigma_n_k)


def sigma_m(cosmo, m, a):
    r"""$\sigma(M, a)$ of the linear spectrum of `cosmo.matter`, for an array of masses at one scale factor."""
    return power.sigma_r(cosmo, lagrangian_radius(cosmo, m), a, k=_SIGMA_K)[0]


def _sigma_and_slope(cosmo, m, a):
    """sigma(M) and d ln sigma / d log10 M (negative), for an array of masses at one scale factor."""
    ln_m = jnp.log(jnp.asarray(m, dtype=float))
    ln_sigma, slope = jax.jvp(lambda x: jnp.log(sigma_m(cosmo, jnp.exp(x), a)), (ln_m,), (jnp.ones_like(ln_m),))
    return jnp.exp(ln_sigma), slope * np.log(10.0)


def get_delta_c(cosmo, a, kind="EdS"):
    r"""The linear collapse threshold $\delta_c$, CCL's `get_delta_c`.

    Args:
        cosmo: The cosmology.
        a: Scale factor (a number or an array).
        kind: `"EdS"`, spherical collapse in Einstein-de Sitter, $\delta_c = (3/20)(12\pi)^{2/3}$; `"EdS_approx"`,
            1.686; `"NakamuraSuto97"`, $\delta_c [1 + 0.012299 \log_{10}\Omega_m(a)]$ (Nakamura & Suto 1997); or
            `"Mead16"` (Mead et al. 2016),

            $$
            \delta_c = [1.59 + 0.0314 \ln\sigma_8(a)]\, [1 + 0.0123 \log_{10}\Omega_m(a)].
            $$


    Returns:
        $\delta_c$. $\Omega_m(a)$ and $\sigma_8(a)$ are those of all matter, as in CCL.
    """
    if kind == "EdS":
        return PHYSICS.delta_c_eds
    if kind == "EdS_approx":
        return 1.686
    if kind not in ("NakamuraSuto97", "Mead16"):
        raise ValueError(f"unknown threshold kind {kind!r}: use 'EdS', 'EdS_approx', 'NakamuraSuto97' or 'Mead16'")
    a = jnp.asarray(a, dtype=float)
    total = cosmo.with_matter("total")
    log_omega = jnp.log10(distances.omega_x(total, a, "matter"))
    if kind == "NakamuraSuto97":
        return PHYSICS.delta_c_eds * (1 + 0.012299 * log_omega)
    sigma8 = power.sigma8(total, jnp.atleast_1d(a)).reshape(a.shape)
    return (1.59 + 0.0314 * jnp.log(sigma8)) * (1 + 0.0123 * log_omega)


def _delta_c(cosmo, a, fit):
    """Collapse threshold: Einstein-de Sitter, or Nakamura & Suto (1997) if fit."""
    if not fit:
        return PHYSICS.delta_c_eds
    return PHYSICS.delta_c_eds * (1 + 0.012299 * jnp.log10(omega_m_of_a(cosmo, a)))
