r"""The Gaussian likelihood of the KiDS-1000 E-mode band powers.

```python
likelihood = KiDSLikelihood.from_config(load_config())
parameters = Parameters(omega_cdm=0.12, omega_b=0.0224, h=0.70, n_s=0.97, S8=0.76)
eqx.filter_jit(likelihood.log_likelihood)(parameters)
eqx.filter_jit(jax.grad(likelihood.log_likelihood))(parameters)
```
"""

from typing import Self

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float

from kids1000.config import Config
from kids1000.data import BandPowerData, load_data
from kids1000.theory import BandPowerTheory, Parameters, PowerSpectrum


class KiDSLikelihood(eqx.Module):
    """The data, their covariance and the prediction.

    Attributes:
        values: The measured band powers, after the scale cuts.
        cholesky: Lower Cholesky factor of their covariance.
        theory: The prediction, `theory(parameters)`.
    """

    values: Float[Array, " n_data"]
    cholesky: Float[Array, "n_data n_data"]
    theory: BandPowerTheory

    @classmethod
    def from_config(cls, config: Config) -> Self:
        """The likelihood of the measurements a configuration names."""
        return cls.from_data(load_data(config.data, config.scale_cuts), config)

    @classmethod
    def from_data(cls, data: BandPowerData, config: Config) -> Self:
        """The likelihood of data already read (or simulated)."""
        return cls(
            values=jnp.asarray(data.values),
            cholesky=jnp.asarray(np.linalg.cholesky(data.covariance)),
            theory=BandPowerTheory.from_data(data, config),
        )

    def whiten(self, vector: Float[Array, " n_data"]) -> Float[Array, " n_data"]:
        """A data vector in units of the noise: with L the Cholesky factor, L^-1 v, of unit covariance."""
        return jax.scipy.linalg.solve_triangular(self.cholesky, vector, lower=True)

    def chi2_of(self, theory: Float[Array, " n_data"]) -> Float[Array, ""]:
        r"""$\chi^2$ of a prediction."""
        whitened = self.whiten(self.values - theory)
        return whitened @ whitened

    def log_likelihood(self, parameters: Parameters, power: PowerSpectrum | None = None) -> Float[Array, ""]:
        r"""$\ln\mathcal{L} = -\chi^2 / 2$, without the constant of the Gaussian, as in the original.

        Args:
            parameters: The parameters.
            power: A nonlinear matter spectrum of one's own, `(k, a, cosmo) -> P`, in place of the cosmology's.
        """
        return -0.5 * self.chi2_of(self.theory(parameters, power))
