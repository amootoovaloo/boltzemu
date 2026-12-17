"""Which trained model (emulator and growth network) covers a cosmology.

    "lcdm"      no massive neutrinos, w0 = -1, wa = 0
    "nu"        EMULATOR_N_MASSIVE_NU degenerate massive species, w0 = -1, wa = 0
    "nu_w"      massive neutrinos and a constant w0 (wa = 0)
    "nu_w0wa"   massive neutrinos and w(a) = w0 + wa (1 - a)

Inside jit a parameter's value is unknown: with massive neutrinos, a traced w0 counts as w0 != -1 and a
traced wa as wa != 0, so the most general model that could be needed is chosen. Without them "lcdm" is
the only model, so it is chosen, and check_lambda verifies w0 = -1, wa = 0 when the values are known
(at run time). Dark energy other than a cosmological constant is covered only together with massive
neutrinos.
"""

import equinox as eqx
import jax

from boltzemu.constants import EMULATOR_N_MASSIVE_NU


def concrete(value):
    """True if the value is known (not traced inside jit)."""
    return not isinstance(value, jax.core.Tracer)


def choose_model(cosmo):
    """The model for this cosmology, or an error if none covers it."""
    w_is_lambda = concrete(cosmo.w0) and float(cosmo.w0) == -1.0
    wa_is_zero = concrete(cosmo.wa) and float(cosmo.wa) == 0.0
    if cosmo.n_massive_nu == 0:
        w_unknown = not (concrete(cosmo.w0) and concrete(cosmo.wa))
        if not w_unknown and not (w_is_lambda and wa_is_zero):
            raise NotImplementedError("dark energy other than a cosmological constant is emulated only with "
                                      f"massive neutrinos (n_massive_nu = {EMULATOR_N_MASSIVE_NU})")
        return "lcdm"
    if cosmo.n_massive_nu != EMULATOR_N_MASSIVE_NU:
        raise NotImplementedError(f"the networks assume {EMULATOR_N_MASSIVE_NU} degenerate massive neutrinos")
    if not wa_is_zero:
        return "nu_w0wa"
    return "nu" if w_is_lambda else "nu_w"


def check_lambda(cosmo, model, result):
    """result, with a run-time error if the "lcdm" networks were chosen inside jit (w0, wa unknown then)
    for a cosmology that is not LCDM."""
    if model != "lcdm" or (concrete(cosmo.w0) and concrete(cosmo.wa)):
        return result
    return eqx.error_if(result, (cosmo.w0 != -1.0) | (cosmo.wa != 0.0),
                        "dark energy other than a cosmological constant is emulated only with massive neutrinos "
                        f"(n_massive_nu = {EMULATOR_N_MASSIVE_NU})")
