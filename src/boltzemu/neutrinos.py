r"""Neutrino masses from their sum, split as CCL's `nu_masses` does.

The splits are `"equal"` (three equal masses), `"normal"` or `"inverted"` (the measured splittings, `PHYSICS.delta_m*`),
`"single"` (one massive species) or `"sum"`. Under a hierarchy the masses are written in terms of the lightest, $l$:

$$
\begin{gathered}
\text{normal: } \left(l,\ \sqrt{l^2 + \Delta m_{21}^2},\ \sqrt{l^2 + \Delta m_{31}^2}\right), \\
\text{inverted: } \left(\sqrt{l^2 - \Delta m_{31}^2},\ \sqrt{l^2 - \Delta m_{31}^2 + \Delta m_{21}^2},\ l\right),
\end{gathered}
$$

with $l$ such that they add up to $\sum m_\nu$. The sum grows with $l$, so Newton's method finds it, in JAX: the
masses are differentiable in the sum. The smallest sums are 0.0592 eV (normal) and 0.0994 eV (inverted).
"""

import jax.numpy as jnp
import numpy as np

from boltzemu.constants import PHYSICS

SPLITS = ("normal", "inverted", "equal", "single", "sum")
NEWTON_STEPS = 50


def _hierarchy(lightest, split):
    if split == "normal":
        return jnp.stack([lightest, jnp.sqrt(lightest**2 + PHYSICS.delta_m21_sq),
                          jnp.sqrt(lightest**2 + PHYSICS.delta_m31_sq_normal)])
    heaviest_pair = lightest**2 - PHYSICS.delta_m31_sq_inverted
    return jnp.stack([jnp.sqrt(heaviest_pair), jnp.sqrt(heaviest_pair + PHYSICS.delta_m21_sq), lightest])


def minimum_sum(split):
    """The smallest sum of masses (eV) a hierarchy allows (lightest mass zero)."""
    if split == "normal":                                   # numpy: a number known when compiling, also under jit
        return float(np.sqrt(PHYSICS.delta_m21_sq) + np.sqrt(PHYSICS.delta_m31_sq_normal))
    inverted = PHYSICS.delta_m31_sq_inverted
    return float(np.sqrt(-inverted) + np.sqrt(PHYSICS.delta_m21_sq - inverted))


def nu_masses(*, Omega_nu_h2=None, mass_split, m_nu=None):  # noqa: N803 (CCL's names)
    r"""The neutrino masses for a sum, as CCL's `nu_masses`; differentiable in the sum.

    Args:
        Omega_nu_h2: The neutrino density $\Omega_\nu h^2$, in place of `m_nu`.
        mass_split: `"normal"`, `"inverted"`, `"equal"`, `"single"` or `"sum"`.
        m_nu: The sum of the masses $\sum m_\nu$, eV (or the masses themselves, returned as they are).

    Returns:
        The masses in eV: three for `"normal"`, `"inverted"` and `"equal"`, one for `"single"`, the sum for `"sum"`;
        none if $\sum m_\nu = 0$.

    Raises:
        ValueError: If the sum is below the smallest one the hierarchy allows.
    """
    if mass_split not in SPLITS:
        raise ValueError(f"mass_split must be one of {SPLITS}")
    if m_nu is None:
        m_nu = PHYSICS.neutrino_ev_per_omega_h2 * Omega_nu_h2
    if np.ndim(m_nu) == 1:                                  # the masses themselves
        return jnp.asarray(m_nu, dtype=float)
    if isinstance(m_nu, (int, float)) and m_nu == 0:
        return jnp.zeros(0)
    m_nu = jnp.asarray(m_nu, dtype=float)
    if mass_split == "sum":
        return m_nu
    if mass_split == "single":
        return jnp.atleast_1d(m_nu)
    if mass_split == "equal":
        return jnp.full(3, m_nu / 3)
    smallest = minimum_sum(mass_split)
    try:
        too_small = float(m_nu) < smallest
    except Exception:                                       # traced (inside jit or grad): not checked
        too_small = False
    if too_small:
        raise ValueError(f"m_nu < {smallest} incompatible with mass hierarchy")
    lightest = m_nu / 3
    for _ in range(NEWTON_STEPS):
        masses = _hierarchy(lightest, mass_split)
        slope = jnp.sum(lightest / masses)                  # d(sum) / d(lightest), each term l / m_i
        lightest = jnp.maximum(lightest - (jnp.sum(masses) - m_nu) / slope, 1e-12)
    return _hierarchy(lightest, mass_split)
