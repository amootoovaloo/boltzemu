"""Transfer function from CLASS, recovered from its linear P(k, z = 0) by inverting equation (1).

T^2(k) is proportional to P(k, 0) / k^n_s; it is normalised so that T -> 1 as k -> 0 (at
CLASS_K_NORM, where the deviation from 1 is below 1e-6). The spectrum is that of cosmo.matter: cold
dark matter and baryons ("cb") or all matter ("total"); without massive neutrinos they are the same.
"""

import jax.numpy as jnp
import numpy as np

from boltzemu import class_runs
from boltzemu.constants import CLASS_K_NORM


def transfer(cosmo, k):
    c = class_runs.for_cosmology(cosmo)
    k = np.atleast_1d(np.asarray(k, dtype=float))
    pk_at = c.pk_cb_lin if cosmo.n_massive_nu and cosmo.matter == "cb" else c.pk_lin
    pk = lambda kk: np.array([pk_at(ki, 0.0) for ki in kk])
    shape = pk(k) / k ** cosmo.n_s
    norm = pk(np.array([CLASS_K_NORM]))[0] / CLASS_K_NORM ** cosmo.n_s
    return jnp.asarray(np.sqrt(shape / norm))
