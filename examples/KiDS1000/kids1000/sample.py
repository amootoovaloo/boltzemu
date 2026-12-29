"""Sample the posterior with NUTS, and save the chains with the settings that made them."""

from pathlib import Path
from time import perf_counter

import jax
import numpy as np
from numpyro.infer import MCMC, init_to_median

from kids1000.config import Config
from kids1000.fisher import initial_inverse_mass
from kids1000.likelihood import KiDSLikelihood
from kids1000.model import model
from kids1000.priors import check_box, split
from kids1000.report import ChainProgress, ReportingNUTS, duration, logger

# what NUTS records at each step, besides the samples
DIAGNOSTICS = ("diverging", "potential_energy", "num_steps")


def run(config: Config, progress_bar: bool = True) -> MCMC:
    """Run the chains of a configuration.

    Parallel chains on a CPU need one JAX device each, set before JAX starts (`__main__`); numpyro runs them one after
    the other, with a warning, if there are fewer.

    Args:
        config: The settings.
        progress_bar: Show live bars in a terminal; without them, the log tells the progress.
    """
    settings = config.sampler
    check_box(config.priors, config.cosmology.transfer_function)
    free, fixed = split(config.priors)
    logger.info("priors: %d free parameters, %d fixed, inside the range of the emulators", len(free), len(fixed))
    logger.info("matter spectrum: %s, emulators %s", config.cosmology.matter_power_spectrum, _emulators(config))

    begin = perf_counter()
    likelihood = KiDSLikelihood.from_config(config)
    logger.info("data: %d band powers after the scale cuts", likelihood.values.size)
    inverse_mass = initial_inverse_mass(likelihood, config.priors)
    logger.info("likelihood and its Fisher matrix ready in %s", duration(perf_counter() - begin))

    progress = ChainProgress(settings.num_warmup, settings.num_samples, settings.num_chains, live=progress_bar)
    kernel = ReportingNUTS(
        model,
        progress=progress,
        dense_mass=True,
        inverse_mass_matrix=inverse_mass,
        target_accept_prob=settings.target_accept,
        max_tree_depth=settings.max_tree_depth,
        init_strategy=init_to_median(),
    )
    mcmc = MCMC(
        kernel,
        num_warmup=settings.num_warmup,
        num_samples=settings.num_samples,
        num_chains=settings.num_chains,
        chain_method=settings.chain_method,
        progress_bar=False,  # `progress` has its own
    )
    logger.info(
        "NUTS: %d chains (%s), %d warm-up steps and %d samples each; compiling first",
        settings.num_chains,
        settings.chain_method,
        settings.num_warmup,
        settings.num_samples,
    )
    begin = perf_counter()
    with progress:
        mcmc.run(jax.random.PRNGKey(settings.seed), likelihood, config.priors, extra_fields=DIAGNOSTICS)
        jax.block_until_ready(mcmc.get_samples())
    logger.info(
        "sampled in %s, with %s likelihood evaluations and as many gradients",
        duration(perf_counter() - begin),
        f"{sum(progress.evaluations.values()):,}",
    )
    return mcmc


def _emulators(config: Config) -> str:
    """The name of the emulators for the log: a path from its set on, or the name in the settings."""
    name = config.cosmology.transfer_function
    path = Path(name)
    return "/".join(path.parts[-2:]) if path.is_absolute() else name


def save(mcmc: MCMC, config: Config) -> None:
    """Save the chains to the configuration's output, a .npz file.

    It holds the samples and `DIAGNOSTICS`, each of shape (n_chains, n_samples, ...), and `settings`, the whole
    configuration as JSON.
    """
    path = config.sampler.output
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {**mcmc.get_samples(group_by_chain=True), **mcmc.get_extra_fields(group_by_chain=True)}
    np.savez(path, settings=config.model_dump_json(), **{name: np.asarray(values) for name, values in arrays.items()})
