r"""CCL's names that carry no physics: its enumerations of options, its abstract classes, its errors and its switches.

They let a CCL script run unchanged. The enumerations are those of CCL 3.3 with CCL's values; they are also strings
(`str` enumerations), so a member and its value are interchangeable wherever boltzemu takes the string:
`ccl.CorrelationTypes.NN == "NN"`. The abstract classes are for `isinstance`: `NzTracer` holds the tracers of a
redshift distribution, `EmulatorPk` the emulated spectra, `Baryons` the baryonic models.
"""

import abc
import dataclasses
import enum
import warnings as warnings_builtin

import numpy as np

from boltzemu.constants import CCL_DEFAULT_PARAMS, CCL_GSL_PARAMS, CCL_PHYSICAL_CONSTANTS, CCL_SPLINE_PARAMS


class CorrelationMethods(str, enum.Enum):
    """The methods of `correlation`."""

    FFTLOG = "fftlog"
    BESSEL = "bessel"
    LEGENDRE = "legendre"


class CorrelationTypes(str, enum.Enum):
    """The angular correlation functions of `correlation`."""

    NN = "NN"
    NG = "NG"
    GG_PLUS = "GG+"
    GG_MINUS = "GG-"


class ExtrapolationMethods(str, enum.Enum):
    """CCL's extrapolation of its splines."""

    NONE = "none"
    CONSTANT = "constant"
    LINX_LINY = "linx_liny"
    LINX_LOGY = "linx_logy"
    LOGX_LINY = "logx_liny"
    LOGX_LOGY = "logx_logy"


class IntegrationMethods(str, enum.Enum):
    """CCL's quadratures of the Limber integral."""

    QAG_QUAD = "qag_quad"
    SPLINE = "spline"


class MatterPowerSpectra(str, enum.Enum):
    """CCL's values of `matter_power_spectrum`; boltzemu adds `"hmcode2020"`."""

    LINEAR = "linear"
    HALOFIT = "halofit"
    CAMB = "camb"
    CALCULATOR = "calculator"
    EMULATOR_NLPK = "emulator"


class NeutrinoMassSplits(str, enum.Enum):
    """CCL's values of `mass_split`."""

    SUM = "sum"
    SINGLE = "single"
    EQUAL = "equal"
    NORMAL = "normal"
    INVERTED = "inverted"
    LIST = "list"


class Species(str, enum.Enum):
    """The species of `omega_x` and `rho_x`."""

    CRITICAL = "critical"
    MATTER = "matter"
    DARK_ENERGY = "dark_energy"
    RADIATION = "radiation"
    CURVATURE = "curvature"
    NEUTRINOS_REL = "neutrinos_rel"
    NEUTRINOS_MASSIVE = "neutrinos_massive"


class TransferFunctions(str, enum.Enum):
    """CCL's values of `transfer_function`; boltzemu's `"emulator"` emulates CLASS, and CCL's Boltzmann codes
    (`"boltzmann_class"`, `"boltzmann_camb"`, `"boltzmann_isitgr"`) are not run."""

    BBKS = "bbks"
    EISENSTEIN_HU = "eisenstein_hu"
    EISENSTEIN_HU_NOWIGGLES = "eisenstein_hu_nowiggles"
    BOLTZMANN_CLASS = "boltzmann_class"
    BOLTZMANN_CAMB = "boltzmann_camb"
    BOLTZMANN_ISITGR = "boltzmann_isitgr"
    CALCULATOR = "calculator"
    EMULATOR_LINPK = "emulator"


class NzTracer(abc.ABC):
    """CCL's abstract tracer of a redshift distribution: `WeakLensing` and `NumberCounts` are registered."""


class EmulatorPk(abc.ABC):
    """CCL's abstract emulated spectrum: CosmicEmu and Baccoemu's are registered."""


class DefaultParams:
    """CCL's `DefaultParams`: its default CMB temperature and that of the massive neutrinos, in units of it.
    boltzemu's `Cosmology` defaults to CLASS's neutrino temperature (`PHYSICS`), which the emulators were trained on."""

    T_CMB = CCL_DEFAULT_PARAMS.T_CMB
    T_ncdm = CCL_DEFAULT_PARAMS.T_ncdm


class CCLError(RuntimeError):
    """CCL's error. boltzemu raises Python's own errors (ValueError, NotImplementedError); this one is for scripts
    that catch it."""


class CCLWarning(RuntimeWarning):
    """CCL's warning."""


class CCLDeprecationWarning(FutureWarning):
    """CCL's deprecation warning."""


class warnings:  # noqa: N801 (CCL's name)
    """CCL's `warnings`: `warnings.warn` as Python's."""

    @staticmethod
    def warn(*args, **kwargs):
        kwargs.pop("importance", None)
        warnings_builtin.warn(*args, **kwargs)


class CCLParameters:
    """CCL's settings objects (`gsl_params`, `spline_params`, `physical_constants`): parameters read and set by
    attribute or by key, `reload()` to CCL's defaults, `freeze()` and `unfreeze()`; an unknown name is a KeyError."""

    def __init__(self, defaults, frozen=False):
        object.__setattr__(self, "_bak", dataclasses.asdict(defaults))
        object.__setattr__(self, "_values", dict(self._bak))
        object.__setattr__(self, "_frozen", frozen)

    def __getattr__(self, name):
        values = object.__getattribute__(self, "_values")
        if name in values:
            return values[name]
        raise AttributeError(name)

    def __setattr__(self, name, value):
        if self._frozen:
            raise AttributeError(f"Instances of {type(self).__name__} are frozen.")
        if name not in self._values:
            raise KeyError(f"Parameter {name} does not exist.")
        self._values[name] = value

    __getitem__ = __getattr__
    __setitem__ = __setattr__

    def __repr__(self):
        return repr(self._values)

    def reload(self):
        """CCL's defaults again."""
        self._values.update(self._bak)

    def freeze(self):
        object.__setattr__(self, "_frozen", True)

    def unfreeze(self):
        object.__setattr__(self, "_frozen", False)


gsl_params = CCLParameters(CCL_GSL_PARAMS)
spline_params = CCLParameters(CCL_SPLINE_PARAMS)
physical_constants = CCLParameters(CCL_PHYSICAL_CONSTANTS, frozen=True)


def check(status, cosmo=None):
    """CCL's check of the status its C library returns: a `CCLError` unless it is 0."""
    if status != 0:
        raise CCLError(f"Error {status}")


def debug_mode(debug):
    """CCL's switch for the messages of its C library, which boltzemu does not have: no effect."""


def update_warning_verbosity(verbosity):
    """CCL's choice of which of its warnings to show: no effect, boltzemu's warnings are Python's."""


def register(cells, cosmicemu, baccoemu):
    """Register boltzemu's classes with the abstract classes."""
    NzTracer.register(cells.WeakLensing)
    NzTracer.register(cells.NumberCounts)
    for spectrum in (cosmicemu._CosmicEmu, baccoemu.BaccoemuLinear, baccoemu.BaccoemuNonlinear):
        EmulatorPk.register(spectrum)


def update_parameters(self, **parameters):
    """CCL's: change some of the object's parameters in place, by name; None leaves one as it is, as in CCL.

    boltzemu's objects are JAX pytrees, otherwise unchanged once built: use this outside `jit` and `grad` (inside them,
    build the object again). A cosmology cannot be changed, as in CCL.
    """

    from boltzemu.jaxccl.halos.massdef import _mass_def  # noqa: PLC0415

    fields = {field.name for field in dataclasses.fields(self)}
    biases = getattr(self, "biases", None)
    for name, value in parameters.items():
        if value is None:
            continue
        if isinstance(biases, dict) and name in biases:  # a PT tracer's bias
            object.__setattr__(self, "biases", {**self.biases, name: value})
        elif name in fields:
            object.__setattr__(self, name, _mass_def(value) if name == "mass_def" else value)
        else:
            raise ValueError(f"{type(self).__name__} has no parameter {name!r}")


def register_updates(*classes):
    """Give CCL's `update_parameters` to these classes (and so their subclasses)."""
    for cls in classes:
        cls.update_parameters = update_parameters


def get_pk_spline_a(cosmo=None, spline_params=None):
    r"""CCL's sampling of the scale factor for $P(k, a)$ tables.

    11 points log-spaced from 0.01 to 0.1, then 40 linear from 0.1 to 1, the first of the linear ones dropped: CCL's
    `A_SPLINE_*` defaults, or the current `spline_params`.
    """
    p = _spline_settings(spline_params)
    log_part = np.logspace(np.log10(p["A_SPLINE_MINLOG_PK"]), np.log10(p["A_SPLINE_MIN_PK"]), p["A_SPLINE_NLOG_PK"])
    lin_part = np.linspace(p["A_SPLINE_MIN_PK"], p["A_SPLINE_MAX"], p["A_SPLINE_NA_PK"])
    return np.concatenate([log_part[:-1], lin_part])


def get_pk_spline_lk(cosmo=None, spline_params=None):
    r"""CCL's sampling of $\ln k$ for $P(k, a)$ tables: from `K_MIN` to `K_MAX`, `N_K` points per decade."""
    p = _spline_settings(spline_params)
    n = int(np.ceil(np.log10(p["K_MAX"] / p["K_MIN"]) * p["N_K"]))
    return np.log(np.logspace(np.log10(p["K_MIN"]), np.log10(p["K_MAX"]), n))


def _spline_settings(given):
    """CCL's spline parameters: those given, else the current `spline_params` (CCL's defaults unless changed)."""
    return dict(spline_params._values) if given is None else {**spline_params._bak, **dict(given)}


def power_function(p_of_k_a):
    r"""CCL's `p_of_k_a`: `None` or `"delta_matter:delta_matter"` (halofit), or a `Pk2D` or a function
    `(k, a, cosmo) -> P`.
    """
    if p_of_k_a is None or p_of_k_a == "delta_matter:delta_matter":
        return None
    if callable(p_of_k_a):
        return p_of_k_a
    raise ValueError("p_of_k_a must be 'delta_matter:delta_matter', a Pk2D or a function `(k, a, cosmo) -> P(k, a)`")
