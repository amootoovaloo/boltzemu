r"""What the analysis does with the prior of a parameter.

It is sampled, checked against the emulators, and described to the Fisher matrix by a mean and a variance. NUTS moves in
an unconstrained space: there, a parameter with a uniform prior is $x$ in

$$
\theta = \mathrm{low} + (\mathrm{high} - \mathrm{low})\, \mathrm{sigmoid}(x),
$$

and one with a normal prior is itself.
"""

import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
from jaxtyping import Array, Float

import boltzemu as bp
from kids1000.config import Prior, Priors


def split(priors: Priors) -> tuple[dict[str, Prior], dict[str, float]]:
    """The priors of the free parameters, and the values of the fixed ones, by name."""
    free = {name: prior for name, prior in priors.items() if prior.fixed is None}
    fixed = {name: prior.fixed for name, prior in priors.items() if prior.fixed is not None}
    return free, fixed


def sample(name: str, prior: Prior) -> Float[Array, ""]:
    """Draw a parameter from its prior, as a numpyro site of that name; a fixed one is its value, and no site."""
    if prior.fixed is not None:
        return jnp.asarray(prior.fixed)
    if prior.uniform is not None:
        return numpyro.sample(name, dist.Uniform(*prior.uniform))
    return numpyro.sample(name, dist.Normal(*prior.normal))


def variance(prior: Prior) -> float:
    """The variance of a free parameter's prior: width^2 / 12 for a uniform one."""
    if prior.uniform is not None:
        low, high = prior.uniform
        return (high - low) ** 2 / 12
    if prior.normal is not None:
        return prior.normal[1] ** 2
    raise ValueError("a fixed parameter has no variance")


def constrain(prior: Prior, x: Float[Array, ""]) -> Float[Array, ""]:
    """The value of a free parameter at the point x of the unconstrained space."""
    if prior.uniform is None:
        return x
    low, high = prior.uniform
    return low + (high - low) * jax.nn.sigmoid(x)


def unconstrained_centre(prior: Prior) -> tuple[float, float]:
    """The middle of a free parameter's prior in the unconstrained space, and the curvature of -ln(prior) there.

    A uniform prior is a logistic distribution in that space, of curvature 1/2 at its middle, zero.
    """
    if prior.uniform is not None:
        return 0.0, 0.5
    mean, sigma = prior.normal
    return mean, sigma**-2


def check_box(priors: Priors, transfer_function: str) -> None:
    """Raise if a prior reaches outside the training box of the emulators, where the likelihood is NaN.

    boltzemu's analytic transfer functions ("eisenstein_hu", ...) have no box, and pass.
    """
    if "/" not in transfer_function:
        return
    for model, emulator in bp.emulator.describe(transfer_function).items():
        for name, (low, high) in emulator["ranges"].items():
            prior: Prior | None = getattr(priors, name, None)
            if prior is None:
                continue
            if prior.normal is not None:
                raise ValueError(f"{name} needs a uniform prior: the emulators cover [{low}, {high}] only")
            first, last = prior.uniform or (prior.fixed, prior.fixed)
            if first < low or last > high:
                raise ValueError(
                    f"the prior of {name}, [{first}, {last}], reaches outside the training box of "
                    f"{transfer_function}/{model}, [{low}, {high}]: narrow it, or use a wider set"
                )
