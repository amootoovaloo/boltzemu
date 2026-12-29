"""The redshift distributions of the sources, shifted by their calibration uncertainties."""

from typing import Self

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float
from scipy.interpolate import CubicSpline


class RedshiftDistributions(eqx.Module):
    r"""The distributions $n_i(z - \delta z_i)$: cubic splines through the histograms, zero outside them.

    Attributes:
        nodes: Redshifts of the histograms.
        coefficients: Coefficients of the cubics of each interval, highest power first.
        shift_cholesky: $L$, with $L L^T$ the covariance of the shifts.
        z: Redshifts at which the shifted distributions are tabulated (static: the grid of the Limber
            integral must be known when compiling).
    """

    nodes: Float[Array, " n_nodes"]
    coefficients: Float[Array, "4 n_intervals n_bins"]
    shift_cholesky: Float[Array, "n_bins n_bins"]
    z: tuple[float, ...] = eqx.field(static=True)

    @classmethod
    def from_histograms(cls, z: np.ndarray, nz: np.ndarray, shift_covariance: np.ndarray, n_z: int) -> Self:
        """Prepare the splines; nz is (n_bins, len(z))."""
        spline = CubicSpline(z, nz.T)
        return cls(
            nodes=jnp.asarray(z),
            coefficients=jnp.asarray(spline.c),
            shift_cholesky=jnp.asarray(np.linalg.cholesky(shift_covariance)),
            z=tuple(np.linspace(0.0, z[-1], n_z).tolist()),
        )

    def shifts(self, u: Float[Array, " n_bins"]) -> Float[Array, " n_bins"]:
        r"""The shifts $\delta z = L u$ of the uncorrelated parameters u."""
        return self.shift_cholesky @ u

    def __call__(self, u: Float[Array, " n_bins"]) -> Float[Array, "n_bins n_z"]:
        """The shifted distributions at `z` (not normalised: the tracers do it)."""

        def one(shift: jax.Array, coefficients: jax.Array) -> jax.Array:
            """One distribution: the cubic of the interval each redshift falls in, once shifted back."""
            x = jnp.asarray(self.z) - shift
            interval = jnp.clip(jnp.searchsorted(self.nodes, x, side="right") - 1, 0, len(self.nodes) - 2)
            values = jnp.polyval(coefficients[:, interval], x - self.nodes[interval])
            return jnp.where((x >= self.nodes[0]) & (x <= self.nodes[-1]), values, 0.0)

        return jax.vmap(one, in_axes=(0, 2))(self.shifts(u), self.coefficients)
