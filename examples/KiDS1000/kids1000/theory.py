r"""The prediction: from the parameters to the cosmology, the angular power spectra and the band powers, in JAX.

Outside the training box of the emulators the prediction is NaN (`priors.check_box` keeps the priors inside).
"""

from collections.abc import Callable, Mapping
from typing import NamedTuple, Self

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float

import boltzemu as bp
from kids1000.band_powers import band_power_matrix
from kids1000.config import N_REDSHIFT_BINS, Config, CosmologyConfig, MatterPowerConfig
from kids1000.data import BandPowerData
from kids1000.redshifts import RedshiftDistributions

Scalar = Float[Array, ""] | float
PowerSpectrum = Callable[[jax.Array, jax.Array, bp.Cosmology], jax.Array]

# the matter density in the definition of S8, sigma8 (Omega_m / 0.3)^(1/2)
S8_OMEGA_M = 0.3
# the names of the shifts of the n(z) among the priors
SHIFTS = tuple(f"u_{i + 1}" for i in range(N_REDSHIFT_BINS))


class Parameters(NamedTuple):
    r"""The parameters of the likelihood.

    Attributes:
        omega_cdm: $\Omega_c h^2$.
        omega_b: $\Omega_b h^2$.
        h: The Hubble constant in 100 km/s/Mpc.
        n_s: The spectral index.
        S8: $\sigma_8 \sqrt{\Omega_m / 0.3}$, with the massive neutrinos in $\Omega_m$.
        log10_T_AGN: $\log_{10}(T_\mathrm{AGN} / \mathrm{K})$, the baryonic feedback of HMcode-2020.
        A_IA: Amplitude of the intrinsic alignments (NLA).
        eta_IA: The power of $(1 + z)$ of that amplitude.
        u: Shifts of the five redshift distributions, in units of their correlated uncertainties.
    """

    omega_cdm: Scalar
    omega_b: Scalar
    h: Scalar
    n_s: Scalar
    S8: Scalar
    log10_T_AGN: Scalar = 7.8
    A_IA: Scalar = 0.0
    eta_IA: Scalar = 0.0
    u: Float[Array, " n_bins"] = np.zeros(N_REDSHIFT_BINS)

    @classmethod
    def from_values(cls, values: Mapping[str, Scalar]) -> Self:
        """The parameters from one value for each name of the priors, `u_1` to `u_5` made an array."""
        values = dict(values)
        u = jnp.stack([jnp.asarray(values.pop(name)) for name in SHIFTS])
        return cls(**values, u=u)


def omega_m_of(cosmo: bp.Cosmology) -> Float[Array, ""]:
    r"""$\Omega_m$ today, the massive neutrinos included."""
    return bp.omega_x(cosmo, 1.0, "matter")


def build_cosmology(
    parameters: Parameters, settings: CosmologyConfig, transfer_function: str | Callable
) -> bp.Cosmology:
    r"""The cosmology of the parameters; $\sigma_8$ follows from $S_8$ and $\Omega_m$."""
    extra = {"hmcode2020": {"halofit_version": settings.halofit_version}}
    uses_hmcode = settings.matter_power_spectrum == "hmcode2020"
    feedback = uses_hmcode and settings.halofit_version == "mead2020_feedback"

    def with_sigma8(sigma8: Scalar) -> bp.Cosmology:
        """The same cosmology with a given sigma8."""
        return bp.Cosmology(
            omega_cdm=parameters.omega_cdm,
            omega_b=parameters.omega_b,
            h=parameters.h,
            n_s=parameters.n_s,
            sigma8=sigma8,
            m_nu=settings.m_nu,
            mass_split=settings.mass_split,
            w0=settings.w0,
            wa=settings.wa,
            transfer_function=transfer_function,
            matter_power_spectrum=settings.matter_power_spectrum,
            extra_parameters=extra if uses_hmcode else None,
            HMCode_logT_AGN=parameters.log10_T_AGN if feedback else None,
        )

    omega_m = omega_m_of(with_sigma8(1.0))  # does not depend on sigma8
    return with_sigma8(parameters.S8 / jnp.sqrt(omega_m / S8_OMEGA_M))


class MatterPower(eqx.Module):
    """The nonlinear matter spectrum, as the linear one times the interpolated ratio of the two.

    The ratio is smooth, so few points are enough: much faster than HMcode at every wavenumber of the integrals.

    Attributes:
        k: Wavenumbers at which the ratio is computed, 1/Mpc.
        a: Scale factors at which it is computed, increasing to one.
    """

    k: Float[Array, " n_k"]
    a: Float[Array, " n_a"]

    @classmethod
    def from_config(cls, config: MatterPowerConfig, z_max: float) -> Self:
        """The points of the table, up to the largest redshift of the sources.

        The wavenumbers are log-spaced below, inside and above the range of the baryon oscillations.
        """
        ends = (config.k_range[0], *config.oscillation_range, config.k_range[1])
        pieces = [np.geomspace(*ends[i : i + 2], n) for i, n in enumerate(config.n_k)]
        a = np.exp(np.linspace(-np.log1p(z_max), 0.0, config.n_z))
        return cls(k=jnp.asarray(np.unique(np.concatenate(pieces))), a=jnp.asarray(a))

    def __call__(self, cosmo: bp.Cosmology) -> PowerSpectrum:
        """The spectrum of a cosmology, as the function `(k, a, cosmo) -> P` that boltzemu's integrals take."""
        ratio = cosmo.nonlin_matter_power(self.k, self.a) / cosmo.linear_matter_power(self.k, self.a)
        table = bp.Pk2D(
            a_arr=self.a, lk_arr=jnp.log(self.k), pk_arr=jnp.log(ratio), extrap_order_lok=0, extrap_order_hik=1
        )

        def power(k: jax.Array, a: jax.Array, of: bp.Cosmology) -> jax.Array:
            """P(k, a) in Mpc^3."""
            return table(k, a) * of.linear_matter_power(k, a)

        return power


class BandPowerTheory(eqx.Module):
    """The predicted band powers, called with the `Parameters`.

    Attributes:
        window: The matrix from angular spectra to each band power, (n_data, n_ell).
        pairs: The two redshift bins of each band power, (2, n_data).
        ell: Multipoles of the angular spectra.
        distributions: The redshift distributions.
        matter_power: The nonlinear matter spectrum.
        settings: The settings of the cosmology.
        z_pivot: Pivot redshift of the intrinsic alignments.
        transfer_function: The emulators of the transfer function, or the name of an analytic one.
    """

    window: Float[Array, "n_data n_ell"]
    pairs: np.ndarray
    ell: Float[Array, " n_ell"]
    distributions: RedshiftDistributions
    matter_power: MatterPower
    settings: CosmologyConfig = eqx.field(static=True)
    z_pivot: float = eqx.field(static=True)
    transfer_function: str | Callable = eqx.field(static=True)

    @classmethod
    def from_data(cls, data: BandPowerData, config: Config) -> Self:
        """Prepare everything that does not depend on the parameters, for the band powers the data hold."""
        name = config.cosmology.transfer_function
        spectra = config.angular_spectra
        ell = np.geomspace(*spectra.ell_range, spectra.n_ell)
        return cls(
            window=jnp.asarray(band_power_matrix(ell, config.band_powers)[data.band]),
            pairs=np.stack([data.bin_1, data.bin_2]),
            ell=jnp.asarray(ell),
            distributions=RedshiftDistributions.from_histograms(data.z, data.nz, data.shift_covariance, spectra.n_z),
            matter_power=MatterPower.from_config(config.matter_power, data.z[-1]),
            settings=config.cosmology,
            z_pivot=config.intrinsic_alignments.z_pivot,
            # a name with a "/" is a family of emulators; the others are boltzemu's own ("eisenstein_hu", ...)
            transfer_function=bp.emulator.load(name, outside_box="nan") if "/" in name else name,
        )

    def cosmology(self, parameters: Parameters) -> bp.Cosmology:
        """The cosmology of the parameters."""
        return build_cosmology(parameters, self.settings, self.transfer_function)

    def angular_spectra(
        self, parameters: Parameters, power: PowerSpectrum | None = None
    ) -> Float[Array, "n_bins n_bins n_ell"]:
        r"""The shear $C_\ell$ of every pair of redshift bins, intrinsic alignments included.

        Args:
            parameters: The parameters.
            power: A nonlinear matter spectrum of one's own, `(k, a, cosmo) -> P`, in place of the cosmology's.
        """
        cosmo = self.cosmology(parameters).solve_growth()  # once, for the table of the spectrum and the integrals
        z = np.asarray(self.distributions.z)
        alignment = parameters.A_IA * ((1 + z) / (1 + self.z_pivot)) ** parameters.eta_IA
        tracers = [
            bp.WeakLensingTracer(cosmo, dndz=(z, nz), ia_bias=(z, alignment))
            for nz in self.distributions(jnp.asarray(parameters.u))
        ]
        chosen = self.matter_power(cosmo) if power is None else power
        return bp.angular_cl_matrix(cosmo, tracers, self.ell, power=chosen)

    def __call__(self, parameters: Parameters, power: PowerSpectrum | None = None) -> Float[Array, " n_data"]:
        """The predicted band powers, in the order of the data; `power` as in `angular_spectra`."""
        spectra = self.angular_spectra(parameters, power)
        return jnp.sum(self.window * spectra[self.pairs[0], self.pairs[1]], axis=-1)
