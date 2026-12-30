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

Any three masses (fewer: the missing ones are zero) are also described by their sum and two shares, each between 0
and 1 (`mass_shares`, `masses_from_shares`): with $m_1 \le m_2 \le m_3$ and $f_i = m_i / \sum m_\nu$,

$$
\text{lightest} = 3 f_1, \qquad \text{middle} = \frac{f_2 - f_1}{(1 - 3 f_1)/2},
$$

so that three equal masses have lightest $= 1$, one massive species lightest $=$ middle $= 0$, and the two
heavier masses are equal at middle $= 1$. The general correction of the emulators takes these inputs.
"""

import jax
import jax.numpy as jnp
import numpy as np

from boltzemu.constants import BACKGROUND, PHYSICS

SPLITS = ("normal", "inverted", "equal", "single", "sum")
HIERARCHIES = ("normal", "inverted")
MASS_SPLITS = (*HIERARCHIES, "equal", "single", "list")  # CCL's ("sum" is for nu_masses only)


def _hierarchy(lightest, split):
    if split == "normal":
        return jnp.stack(
            [
                lightest,
                jnp.sqrt(lightest**2 + PHYSICS.delta_m21_sq),
                jnp.sqrt(lightest**2 + PHYSICS.delta_m31_sq_normal),
            ]
        )
    heaviest_pair = lightest**2 - PHYSICS.delta_m31_sq_inverted
    return jnp.stack([jnp.sqrt(heaviest_pair), jnp.sqrt(heaviest_pair + PHYSICS.delta_m21_sq), lightest])


def minimum_sum(split):
    """The smallest sum of masses (eV) a hierarchy allows (lightest mass zero)."""
    if split == "normal":  # numpy: a number known when compiling, also under jit
        return float(np.sqrt(PHYSICS.delta_m21_sq) + np.sqrt(PHYSICS.delta_m31_sq_normal))
    inverted = PHYSICS.delta_m31_sq_inverted
    return float(np.sqrt(-inverted) + np.sqrt(PHYSICS.delta_m21_sq - inverted))


def nu_masses(*, Omega_nu_h2=None, mass_split, m_nu=None):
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
    if np.ndim(m_nu) == 1:  # the masses themselves
        return jnp.asarray(m_nu, dtype=float)
    if isinstance(m_nu, (int, float)) and m_nu == 0:
        return jnp.zeros(0)
    if not isinstance(m_nu, jax.core.Tracer):  # a known sum inside jit: solved now, not in the compiled function
        with jax.ensure_compile_time_eval():
            return _masses_of_sum(jnp.asarray(m_nu, dtype=float), mass_split)
    return _masses_of_sum(m_nu, mass_split)


def _masses_of_sum(m_nu, mass_split):
    """`nu_masses` of a sum that is not zero, an array."""
    if mass_split == "sum":
        return m_nu
    if mass_split == "single":
        return jnp.atleast_1d(m_nu)
    if mass_split == "equal":
        return jnp.full(3, m_nu / 3)
    smallest = minimum_sum(mass_split)
    try:
        too_small = float(m_nu) < smallest
    except Exception:  # traced (inside jit or grad): not checked
        too_small = False
    if too_small:
        raise ValueError(f"m_nu < {smallest} incompatible with mass hierarchy")

    def newton_step(lightest, total):
        masses = _hierarchy(lightest, mass_split)
        slope = jnp.sum(lightest / masses)  # d(sum) / d(lightest), each term l / m_i
        return jnp.maximum(lightest - (jnp.sum(masses) - total) / slope, 1e-12)

    # the root without derivatives, in a loop that compiles as one step; two more steps give its first and second ones
    fixed = jax.lax.stop_gradient(m_nu)
    steps = BACKGROUND.neutrino_newton_steps
    lightest = jax.lax.fori_loop(0, steps, lambda _, value: newton_step(value, fixed), fixed / 3)
    lightest = newton_step(newton_step(jax.lax.stop_gradient(lightest), m_nu), m_nu)
    return _hierarchy(lightest, mass_split)


def mass_shares(masses):
    r"""The two shares (module docstring) of a list of one to three masses: (lightest, middle), each in [0, 1];
    middle is 0 for three equal masses, where any value gives the same masses. Differentiable in the masses."""
    masses = jnp.asarray(masses, dtype=float)
    m = jnp.sort(jnp.concatenate([jnp.zeros(3 - masses.shape[0]), masses]))
    total = jnp.sum(m)
    f1, f2 = m[0] / total, m[1] / total
    room = (1 - 3 * f1) / 2
    middle = jnp.where(room > 1e-12, (f2 - f1) / jnp.maximum(room, 1e-12), 0.0)
    return 3 * f1, middle


def masses_from_shares(total, lightest, middle):
    r"""The three masses, lightest first, of a sum (eV) and two shares (module docstring)."""
    f1 = jnp.asarray(lightest, dtype=float) / 3
    f2 = f1 + jnp.asarray(middle, dtype=float) * (1 - 3 * f1) / 2
    return jnp.asarray(total, dtype=float) * jnp.stack([f1, f2, 1 - f1 - f2])


def from_list(masses, mass_split):
    """CCL's list of masses: (sum, split, masses). Zero masses are dropped, as in CCL; a list that is one of the
    named splits for its sum becomes that split (three equal masses, one mass, or a hierarchy), so that every
    backend, the emulators' corrections included, treats it as such; any other list is kept as "list". A traced
    list (inside jit or grad) is kept whole."""
    if any(isinstance(mass, jax.core.Tracer) for mass in jax.tree_util.tree_leaves(masses)):
        values = jnp.asarray(masses, dtype=float)
        return jnp.sum(values), "list", values
    values = np.asarray(masses, dtype=float)  # known, also inside jit
    nonzero = np.sort(values[values > 0])
    total = float(np.sum(nonzero))
    if len(nonzero) == 0:
        return 0.0, mass_split if mass_split != "list" else "normal", None
    if len(nonzero) == 1:
        return total, "single", None
    if len(nonzero) == 3 and np.allclose(nonzero, total / 3, rtol=BACKGROUND.mass_list_rtol, atol=0):
        return total, "equal", None
    for split in HIERARCHIES if len(nonzero) == 3 else ():  # two masses: never a hierarchy
        if total >= minimum_sum(split):
            with jax.ensure_compile_time_eval():  # numbers, also inside jit
                named = np.sort(np.asarray(nu_masses(m_nu=total, mass_split=split)))
            if np.allclose(nonzero, named, rtol=BACKGROUND.mass_list_rtol, atol=BACKGROUND.mass_list_atol):
                return total, split, None
    return total, "list", jnp.asarray(nonzero)


def massive_species(m_nu, mass_split):
    """The number of massive neutrino species, as CCL counts them: none without mass, one for "single", three
    otherwise. Under jit or grad, where m_nu has no value, the masses are taken to be nonzero."""
    if not isinstance(m_nu, jax.core.Tracer) and float(np.asarray(m_nu)) == 0:
        return 0
    return 1 if mass_split == "single" else 3
