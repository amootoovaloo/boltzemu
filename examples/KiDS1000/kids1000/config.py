"""The settings of the analysis: `configs/kids1000.toml`, read and checked by pydantic.

One class for each section of the file; a missing, misspelt or badly typed setting is refused with its name.
"""

import tomllib
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import AfterValidator, BaseModel, ConfigDict, PositiveFloat, PositiveInt, model_validator

KIDS = Path(__file__).resolve().parent.parent  # examples/KiDS1000: the relative paths of the settings start here
DEFAULT_CONFIG = KIDS / "configs" / "kids1000.toml"
N_REDSHIFT_BINS = 5


def _increasing(values: tuple[float, float]) -> tuple[float, float]:
    """The check of a range: its first value is below its second."""
    if not values[0] < values[1]:
        raise ValueError(f"the range {values} must be increasing")
    return values


Range = Annotated[tuple[float, float], AfterValidator(_increasing)]


class _Settings(BaseModel):
    """What every section shares: immutable, and no unknown names."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class DataConfig(_Settings):
    r"""The files, and the names of the tables (FITS extensions) in the data file.

    Attributes:
        file: The FITS file of KiDS-1000.
        data_extension: The table of band powers.
        covariance_extension: Their covariance.
        redshift_extension: The redshift distributions of the sources.
        shift_covariance_file: The covariance of the shifts of those distributions, a text file.
    """

    file: Path
    data_extension: str
    covariance_extension: str
    redshift_extension: str
    shift_covariance_file: Path


class ScaleCuts(_Settings):
    r"""Which band powers are kept.

    Attributes:
        ell_range: Those whose centre lies in this range of multipoles.
        cut_pairs: Pairs of redshift bins to leave out, counted from 1, in either order.
    """

    ell_range: Range
    cut_pairs: tuple[tuple[int, int], ...] = ()


class BandPowerConfig(_Settings):
    r"""How the band powers were measured, and the precision of their window functions.

    Attributes:
        theta_range: Angular separations of the measured correlation functions, arcmin.
        ell_range: Multipoles from the first band to the last.
        n_bands: Number of log-spaced bands.
        apodisation_width: Width in $\ln\theta$ of the smooth edges of the angular range; 0: sharp edges.
        n_theta: Angles of the integral over separations.
        n_ell_window: Multipoles of the integral over the angular spectra.
    """

    theta_range: Range
    ell_range: Range
    n_bands: PositiveInt
    apodisation_width: float
    n_theta: PositiveInt
    n_ell_window: PositiveInt


class AngularSpectraConfig(_Settings):
    r"""The angular power spectra $C_\ell$.

    Attributes:
        ell_range: Smallest and largest multipole.
        n_ell: Number of log-spaced multipoles; a cubic spline between them.
        n_z: Number of redshifts at which the shifted distributions are tabulated.
    """

    ell_range: Range
    n_ell: PositiveInt
    n_z: PositiveInt


class MatterPowerConfig(_Settings):
    r"""The table of the ratio of the nonlinear to the linear matter spectrum.

    Attributes:
        k_range: Smallest and largest wavenumber, 1/Mpc.
        oscillation_range: The baryon oscillations, sampled more finely, 1/Mpc.
        n_k: Wavenumbers below, inside and above that range.
        n_z: Number of redshifts.
    """

    k_range: Range
    oscillation_range: Range
    n_k: tuple[PositiveInt, PositiveInt, PositiveInt]
    n_z: PositiveInt


class CosmologyConfig(_Settings):
    r"""What the parameters do not set in the cosmology; the names are boltzemu's.

    Attributes:
        transfer_function: A family of emulators, by name or by path, or an analytic transfer function of boltzemu.
        matter_power_spectrum: The nonlinear matter spectrum.
        halofit_version: The version of HMcode-2020, with or without baryonic feedback.
        m_nu: Sum of the neutrino masses, eV.
        mass_split: How the sum is shared between the species.
        w0: Dark-energy equation of state today.
        wa: Its evolution.
    """

    transfer_function: str
    matter_power_spectrum: Literal["hmcode2020", "halofit", "linear"]
    halofit_version: Literal["mead2020", "mead2020_feedback"]
    m_nu: float
    mass_split: Literal["normal", "inverted", "equal", "single"]
    w0: float
    wa: float


class IntrinsicAlignmentConfig(_Settings):
    r"""The intrinsic alignments of galaxies (NLA).

    Attributes:
        z_pivot: Redshift at which the amplitude is `A_IA`.
    """

    z_pivot: float


class Prior(_Settings):
    r"""The prior of one parameter: exactly one of the three.

    Attributes:
        uniform: A flat prior, from low to high.
        normal: A Gaussian prior: mean and standard deviation.
        fixed: A fixed value: the parameter is not sampled.
    """

    uniform: Range | None = None
    normal: tuple[float, PositiveFloat] | None = None
    fixed: float | None = None

    @model_validator(mode="after")
    def _exactly_one(self) -> Self:
        """Refuse none, or more than one, of the three."""
        if sum(value is not None for value in (self.uniform, self.normal, self.fixed)) != 1:
            raise ValueError("a prior takes exactly one of uniform, normal and fixed")
        return self


class Priors(_Settings):
    """The prior of every parameter (`theory.Parameters` says what each is)."""

    omega_cdm: Prior
    omega_b: Prior
    h: Prior
    n_s: Prior
    S8: Prior
    log10_T_AGN: Prior
    A_IA: Prior
    eta_IA: Prior
    u_1: Prior
    u_2: Prior
    u_3: Prior
    u_4: Prior
    u_5: Prior

    def items(self) -> list[tuple[str, Prior]]:
        """The names and the priors, as a dictionary gives them."""
        return [(name, getattr(self, name)) for name in type(self).model_fields]


class SamplerConfig(_Settings):
    r"""The settings of NUTS.

    Attributes:
        num_warmup: Warm-up steps of each chain.
        num_samples: Samples of each chain after the warm-up.
        num_chains: Number of chains.
        chain_method: How they run: `"parallel"` (one CPU device each), `"sequential"` or `"vectorized"`.
        target_accept: Target acceptance probability of the step-size adaptation.
        max_tree_depth: A trajectory has at most two to this power steps.
        seed: Seed of the random numbers.
        output: The file of the chains (.npz).
    """

    num_warmup: PositiveInt
    num_samples: PositiveInt
    num_chains: PositiveInt
    chain_method: Literal["parallel", "sequential", "vectorized"]
    target_accept: float
    max_tree_depth: PositiveInt
    seed: int
    output: Path


class Config(_Settings):
    """The whole of a configuration file, one attribute for each of its sections."""

    data: DataConfig
    scale_cuts: ScaleCuts
    band_powers: BandPowerConfig
    angular_spectra: AngularSpectraConfig
    matter_power: MatterPowerConfig
    cosmology: CosmologyConfig
    intrinsic_alignments: IntrinsicAlignmentConfig
    priors: Priors
    sampler: SamplerConfig


def load_config(path: str | Path = DEFAULT_CONFIG) -> Config:
    """Read and check a configuration.

    Its relative paths start at `KIDS`, wherever the file is and whatever folder the program runs in. An emulator family
    is looked for there too (`"my-emulators/transfer"`); if there is none, it is a name that boltzemu knows
    (`"wideprior/transfer"`).
    """
    with Path(path).open("rb") as file:
        values = tomllib.load(file)
    for section, name in (("data", "file"), ("data", "shift_covariance_file"), ("sampler", "output")):
        values[section][name] = KIDS / values[section][name]
    emulators = KIDS / values["cosmology"]["transfer_function"]
    if emulators.exists():
        values["cosmology"]["transfer_function"] = str(emulators)
    return Config.model_validate(values)
