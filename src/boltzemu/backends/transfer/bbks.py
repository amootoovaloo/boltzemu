r"""The BBKS transfer function (Bardeen, Bond, Kaiser & Szalay 1986), with Sugiyama's (1995) baryon correction, as
CCL computes it (`transfer_function="bbks"`), k in 1/Mpc:

$$
T(q) = \frac{\ln(1 + 2.34 q)}{2.34 q}
\left[1 + 3.89 q + (16.1 q)^2 + (5.46 q)^3 + (6.71 q)^4\right]^{-1/4},
\qquad
q = \frac{(T_\mathrm{CMB}/2.7\,\mathrm{K})^2\, k}{\Omega_m h^2\, e^{-\Omega_b (1 + \sqrt{2h}/\Omega_m)}}.
$$

A fit to cold dark matter with a small baryon fraction: no baryon oscillations, a few percent from a Boltzmann code
near the turnover. As in CCL, it applies to any cosmology: $\Omega_m$ counts the massive neutrinos today, and dark
energy, $N_\mathrm{eff}$ and the neutrinos' free streaming act only through the growth factor (CCL's) that carries
$T(k)$ in time.
"""

import jax.numpy as jnp


def transfer_of_k(k, omega_cdm, omega_b, h, t_cmb):
    """T(k) of BBKS with Sugiyama's shape parameter."""
    k = jnp.asarray(k, dtype=float)
    om_m, om_b = (omega_cdm + omega_b) / h**2, omega_b / h**2
    gamma = om_m * h**2 * jnp.exp(-om_b * (1 + jnp.sqrt(2 * h) / om_m))       # Gamma h, in 1/Mpc
    q = (t_cmb / 2.7) ** 2 * k / gamma
    return (jnp.log1p(2.34 * q) / (2.34 * q)
            * (1 + 3.89 * q + (16.1 * q) ** 2 + (5.46 * q) ** 3 + (6.71 * q) ** 4) ** -0.25)


def clustering_omega_cdm(cosmo):
    r"""$\omega_\mathrm{cdm}$ plus the massive neutrinos' $\Omega_\nu h^2$ today: the matter of CCL's fitting
    functions."""
    if not cosmo.n_massive_nu:
        return cosmo.omega_cdm
    return cosmo.omega_cdm + cosmo.expansion.omega_nu(1.0) * cosmo.h**2


def transfer(cosmo, k):
    return transfer_of_k(k, clustering_omega_cdm(cosmo), cosmo.omega_b, cosmo.h, cosmo.T_CMB)
