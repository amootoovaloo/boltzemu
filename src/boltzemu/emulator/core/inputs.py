"""The inputs an emulator may take, named as a Cosmology supplies them.

    parameters   omega_cdm, omega_b, h, n_s, sigma8, A_s, m_nu, w0, wa
    derived      Omega_c, Omega_b, Omega_cb (cold dark matter and baryons), Omega_m (with the massive neutrinos),
                 omega_m (Omega_m h^2), S8 = sigma8 (Omega_m / 0.3)^(1/2), ln10_10_A_s = ln(10^10 A_s)

An emulator whose description names anything else is refused when it is loaded; one that needs sigma8 (or
A_s) from a Cosmology given the other is refused when it is evaluated, with a clear error.
"""

import jax.numpy as jnp


def _omega_m(cosmo):
    neutrinos = cosmo.expansion.omega_nu(1.0) if cosmo.n_massive_nu else 0.0
    return cosmo.omega_m + neutrinos


def _given(cosmo, name):
    value = getattr(cosmo, name)
    if value is None:
        raise ValueError(f"this emulator takes {name} as an input, and the Cosmology does not set it")
    return value


PARAMETERS = ("omega_cdm", "omega_b", "h", "n_s", "sigma8", "A_s", "m_nu", "w0", "wa")
DERIVED = {
    "Omega_c": lambda cosmo: cosmo.omega_cdm / cosmo.h**2,
    "Omega_b": lambda cosmo: cosmo.omega_b / cosmo.h**2,
    "Omega_cb": lambda cosmo: cosmo.omega_m,
    "Omega_m": _omega_m,
    "omega_m": lambda cosmo: _omega_m(cosmo) * cosmo.h**2,
    "S8": lambda cosmo: _given(cosmo, "sigma8") * jnp.sqrt(_omega_m(cosmo) / 0.3),
    "ln10_10_A_s": lambda cosmo: jnp.log(1e10 * _given(cosmo, "A_s")),
}
NAMES = PARAMETERS + tuple(DERIVED)


def check(names):
    """Refuse inputs a Cosmology cannot supply."""
    unknown = [name for name in names if name not in NAMES]
    if unknown:
        raise ValueError(f"unknown emulator inputs {unknown}: a Cosmology supplies {', '.join(NAMES)}")


def values(cosmo, names):
    """The inputs of a Cosmology, in the order of names."""
    return [_given(cosmo, name) if name in PARAMETERS else DERIVED[name](cosmo) for name in names]
