"""Transfer function from CLASS, recovered from its linear P(k, z = 0) by inverting equation (1).

T^2(k) is proportional to P(k, 0) / k^n_s; it is normalised so that T -> 1 as k -> 0 (at
CLASS_K_NORM, where the deviation from 1 is below 1e-6). The spectrum is that of cosmo.matter: cold
dark matter and baryons ("cb") or all matter ("total"); without massive neutrinos they are the same.
"""

import jax.numpy as jnp
import numpy as np

from boltzemu.backends import class_runs
from boltzemu.constants import CLASS_K_NORM


def transfer(cosmo, k):
    c = class_runs.for_cosmology(cosmo)
    k = np.atleast_1d(np.asarray(k, dtype=float))
    cb = bool(cosmo.n_massive_nu) and cosmo.matter == "cb"
    shape = class_runs.linear_power(c, k, 0.0, cb) / k ** cosmo.n_s
    norm = class_runs.linear_power(c, CLASS_K_NORM, 0.0, cb)[0] / CLASS_K_NORM ** cosmo.n_s
    return jnp.asarray(np.sqrt(shape / norm))
