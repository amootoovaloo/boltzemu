r"""Eisenstein & Hu (1998, ApJ 496, 605) transfer function, k in 1/Mpc.

`transfer` includes the baryon acoustic oscillations (their section 3); `transfer_no_wiggle`
is their zero-baryon form with the baryon-suppressed shape (their section 4.2), useful for
isolating the wiggles. As in CCL, they apply to any cosmology, with the massive neutrinos counted in $\Omega_m$ today
(`bbks.clustering_omega_cdm`); the rest of the physics acts through the growth factor.
"""

import jax.numpy as jnp

from boltzemu.backends.transfer.bbks import clustering_omega_cdm
from boltzemu.constants import PHYSICS


def _scales(omega_cdm, omega_b, t_cmb):
    om = omega_cdm + omega_b                     # omega_m = Omega_m h^2
    fb = omega_b / om
    theta = t_cmb / 2.7
    z_eq = 2.50e4 * om * theta**-4
    k_eq = 7.46e-2 * om * theta**-2              # 1/Mpc
    b1 = 0.313 * om**-0.419 * (1 + 0.607 * om**0.674)
    b2 = 0.238 * om**0.223
    z_d = 1291 * om**0.251 / (1 + 0.659 * om**0.828) * (1 + b1 * omega_b**b2)

    def R(z):
        """Baryon-to-photon momentum density ratio, EH98 equation (5)."""
        return 31.5 * omega_b * theta**-4 * (z / 1e3) ** -1

    R_eq, R_d = R(z_eq), R(z_d)
    s = (2 / (3 * k_eq) * jnp.sqrt(6 / R_eq)
         * jnp.log((jnp.sqrt(1 + R_d) + jnp.sqrt(R_d + R_eq)) / (1 + jnp.sqrt(R_eq))))   # sound horizon, Mpc
    k_silk = 1.6 * omega_b**0.52 * om**0.73 * (1 + (10.4 * om) ** -0.95)
    return dict(om=om, fb=fb, theta=theta, z_eq=z_eq, k_eq=k_eq, z_d=z_d, R_d=R_d, s=s, k_silk=k_silk)


def _t0(q, alpha, beta):
    # EH98 equations (19)-(20)
    L = jnp.log(jnp.e + 1.8 * beta * q)
    C = 14.2 / alpha + 386 / (1 + 69.9 * q**1.08)
    return L / (L + C * q**2)


def transfer_of_k(k, omega_cdm, omega_b, t_cmb=PHYSICS.t_cmb):
    """T(k) with baryon wiggles."""
    k = jnp.asarray(k, dtype=float)
    p = _scales(omega_cdm, omega_b, t_cmb)
    om, fb, s, k_eq = p["om"], p["fb"], p["s"], p["k_eq"]
    fc = 1 - fb
    q = k / (13.41 * k_eq)

    # cold dark matter, equations (9)-(12), (17)-(18)
    a1 = (46.9 * om) ** 0.670 * (1 + (32.1 * om) ** -0.532)
    a2 = (12.0 * om) ** 0.424 * (1 + (45.0 * om) ** -0.582)
    alpha_c = a1**-fb * a2 ** (-(fb**3))
    bb1 = 0.944 / (1 + (458 * om) ** -0.708)
    bb2 = (0.395 * om) ** -0.0266
    beta_c = 1 / (1 + bb1 * (fc**bb2 - 1))
    f = 1 / (1 + (k * s / 5.4) ** 4)
    T_c = f * _t0(q, 1.0, beta_c) + (1 - f) * _t0(q, alpha_c, beta_c)

    # baryons, equations (14)-(15), (21)-(24)
    y = (1 + p["z_eq"]) / (1 + p["z_d"])
    G = y * (-6 * jnp.sqrt(1 + y) + (2 + 3 * y) * jnp.log((jnp.sqrt(1 + y) + 1) / (jnp.sqrt(1 + y) - 1)))
    alpha_b = 2.07 * k_eq * s * (1 + p["R_d"]) ** -0.75 * G
    beta_node = 8.41 * om**0.435
    s_tilde = s / (1 + (beta_node / (k * s)) ** 3) ** (1 / 3)
    beta_b = 0.5 + fb + (3 - 2 * fb) * jnp.sqrt((17.2 * om) ** 2 + 1)
    T_b = (_t0(q, 1.0, 1.0) / (1 + (k * s / 5.2) ** 2)
           + alpha_b / (1 + (beta_b / (k * s)) ** 3) * jnp.exp(-((k / p["k_silk"]) ** 1.4)))
    T_b = T_b * jnp.sinc(k * s_tilde / jnp.pi)

    return fb * T_b + fc * T_c


def transfer_no_wiggle_of_k(k, omega_cdm, omega_b, t_cmb=PHYSICS.t_cmb):
    """T(k) without wiggles, EH98 equations (26), (28)-(31)."""
    k = jnp.asarray(k, dtype=float)
    om = omega_cdm + omega_b
    fb = omega_b / om
    theta = t_cmb / 2.7
    alpha_gamma = 1 - 0.328 * jnp.log(431 * om) * fb + 0.38 * jnp.log(22.3 * om) * fb**2
    s = 44.5 * jnp.log(9.83 / om) / jnp.sqrt(1 + 10 * omega_b**0.75)            # Mpc
    gamma_h = om * (alpha_gamma + (1 - alpha_gamma) / (1 + (0.43 * k * s) ** 4))  # Gamma_eff h, in 1/Mpc units
    q = k * theta**2 / gamma_h
    L0 = jnp.log(2 * jnp.e + 1.8 * q)                   # EH98 equations (28)-(29)
    C0 = 14.2 + 731 / (1 + 62.5 * q)
    return L0 / (L0 + C0 * q**2)


def transfer(cosmo, k):
    return transfer_of_k(k, clustering_omega_cdm(cosmo), cosmo.omega_b, cosmo.T_CMB)


def transfer_no_wiggle(cosmo, k):
    return transfer_no_wiggle_of_k(k, clustering_omega_cdm(cosmo), cosmo.omega_b, cosmo.T_CMB)
