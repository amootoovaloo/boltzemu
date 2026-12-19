"""Growth factor from CLASS.

CLASS normalises D(z = 0) = 1. To keep the convention of plan.md (D -> a in matter domination),
the CLASS result is rescaled to share D(0) with the ODE backend; only the redshift dependence
comes from CLASS.
"""

import jax.numpy as jnp
import numpy as np

from boltzemu.backends import class_runs
from boltzemu.backends.growth import ode


def growth(cosmo, z):
    c = class_runs.for_cosmology(cosmo)
    z = np.atleast_1d(np.asarray(z, dtype=float))
    d = np.array([c.scale_independent_growth_factor(zi) for zi in z])
    return jnp.asarray(d) * ode.growth(cosmo, 0.0)[0]
