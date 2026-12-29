r"""The Fisher matrix of the likelihood: what the data can tell about each parameter, from derivatives at one point.

For Gaussian data of covariance $C$ and a prediction $t(\theta)$,

$$
F = \left(\frac{\partial t}{\partial\theta}\right)^\mathsf{T} C^{-1} \frac{\partial t}{\partial\theta},
$$

and near its maximum the posterior is a Gaussian of covariance $(F + P)^{-1}$, with $P$ the inverse covariance of the
prior. The derivatives are exact (`jax.jacfwd`).
"""

from collections.abc import Callable, Mapping, Sequence

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float

from kids1000.config import Prior, Priors
from kids1000.likelihood import KiDSLikelihood
from kids1000.priors import constrain, split, unconstrained_centre, variance
from kids1000.theory import Parameters


def _fisher_at(
    likelihood: KiDSLikelihood,
    centre: Float[Array, " n"],
    parameters_at: Callable[[Float[Array, " n"]], Parameters],
) -> Float[np.ndarray, "n n"]:
    """The Fisher matrix of any coordinates of the parameters, at `centre`; `parameters_at` gives the parameters."""

    def whitened_theory(x: Float[Array, " n"]) -> Float[Array, " n_data"]:
        """The prediction in units of the noise, whose derivatives' squares add up to the Fisher matrix."""
        return likelihood.whiten(likelihood.theory(parameters_at(x)))

    jacobian = np.asarray(eqx.filter_jit(jax.jacfwd(whitened_theory))(centre))
    return jacobian.T @ jacobian


def fisher_matrix(
    likelihood: KiDSLikelihood, values: Mapping[str, float], free: Sequence[str]
) -> Float[np.ndarray, "n n"]:
    """The Fisher matrix of some parameters.

    Args:
        likelihood: The likelihood.
        values: The point: a value for every parameter, by the name of its prior.
        free: The parameters of the matrix, in its order; the others are held at their values.
    """

    def parameters_at(x: Float[Array, " n"]) -> Parameters:
        """The parameters, with the free ones at x."""
        return Parameters.from_values({**values, **dict(zip(free, x))})

    return _fisher_at(likelihood, jnp.array([float(values[name]) for name in free]), parameters_at)


def prior_precision(priors: Mapping[str, Prior], free: Sequence[str]) -> Float[np.ndarray, "n n"]:
    """The inverse covariance of the priors: a uniform one counts as a Gaussian of the same variance, width^2 / 12."""
    return np.diag([1 / variance(priors[name]) for name in free])


def initial_inverse_mass(likelihood: KiDSLikelihood, priors: Priors) -> dict[tuple[str, ...], Float[np.ndarray, "n n"]]:
    """The inverse mass matrix NUTS starts from: the covariance expected of the parameters in its unconstrained space.

    S8 is measured to 3% of the width of its prior; starting from this estimate spares the warm-up from finding that
    out. The derivatives are taken at the middle of the priors.

    Returns:
        The matrix as numpyro takes it, keyed by the names of its parameters.
    """
    free, fixed = split(priors)
    names = tuple(sorted(free))  # numpyro's order

    def parameters_at(x: Float[Array, " n"]) -> Parameters:
        """The parameters at a point of the unconstrained space."""
        return Parameters.from_values({**fixed, **{name: constrain(free[name], v) for name, v in zip(names, x)}})

    centre, curvature = np.transpose([unconstrained_centre(free[name]) for name in names])
    fisher = _fisher_at(likelihood, jnp.asarray(centre), parameters_at)
    return {names: np.linalg.inv(fisher + np.diag(curvature))}
