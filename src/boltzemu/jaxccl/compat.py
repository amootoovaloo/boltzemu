r"""CCL's names that carry no physics: its enumerations of options, its abstract classes, its errors and its switches.

They let a CCL script run unchanged. The enumerations are those of CCL 3.3 with CCL's values; they are also strings
(`str` enumerations), so a member and its value are interchangeable wherever boltzemu takes the string:
`ccl.CorrelationTypes.NN == "NN"`. The abstract classes are for `isinstance`: `NzTracer` holds the tracers of a
redshift distribution, `EmulatorPk` the emulated spectra, `Baryons` the baryonic models.
"""

import abc
import enum
import warnings as warnings_builtin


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


class NzTracer(abc.ABC):  # noqa: B024 (an abstract class for isinstance only, as CCL's)
    """CCL's abstract tracer of a redshift distribution: `WeakLensing` and `NumberCounts` are registered."""


class EmulatorPk(abc.ABC):  # noqa: B024
    """CCL's abstract emulated spectrum: CosmicEmu and Baccoemu's are registered."""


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
