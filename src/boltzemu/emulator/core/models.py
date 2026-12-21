"""Which trained model (emulator and growth network) covers a cosmology.

    "lcdm"      no massive neutrinos, w0 = -1, wa = 0
    "nu"        EMULATORS.n_massive_nu degenerate massive species, w0 = -1, wa = 0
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
import jax.numpy as jnp
import numpy as np

from boltzemu.constants import EMULATORS, PHYSICS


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
                                      f"massive neutrinos (n_massive_nu = {EMULATORS.n_massive_nu})")
        return "lcdm"
    single = getattr(cosmo, "mass_split", "equal") == "single" and cosmo.n_massive_nu == 1   # the "single" correction
    if cosmo.n_massive_nu != EMULATORS.n_massive_nu and not single:
        raise NotImplementedError(f"the networks assume {EMULATORS.n_massive_nu} degenerate massive neutrinos")
    if not wa_is_zero:
        return "nu_w0wa"
    return "nu" if w_is_lambda else "nu_w"


def standard_background(cosmo, what, result):
    """result, refused (with an error, at run time inside jit) if the cosmology's background is not the one the
    growth networks were trained on: flat, N_eff = 3.044, T_CMB = 2.7255 K, equal neutrino masses."""

    message = (f"{what} assume a flat universe with N_eff = {PHYSICS.n_eff}, T_CMB = {PHYSICS.t_cmb} K and equal "
               'neutrino masses: use growth="ode"')
    if getattr(cosmo, "mass_split", "equal") != "equal":
        raise ValueError(message)
    fields = ((cosmo.Omega_k, 0.0), (cosmo.N_eff, PHYSICS.n_eff), (cosmo.T_CMB, PHYSICS.t_cmb))
    if all(concrete(v) for v, _ in fields):
        if any(float(v) != default for v, default in fields):
            raise ValueError(message)
        return result
    different = jnp.asarray(False)
    for value, default in fields:
        different = different | (value != default)
    return eqx.error_if(result, different, message)


def check_lambda(cosmo, model, result):
    """result, with a run-time error if the "lcdm" networks were chosen inside jit (w0, wa unknown then)
    for a cosmology that is not LCDM."""
    if model != "lcdm" or (concrete(cosmo.w0) and concrete(cosmo.wa)):
        return result
    return eqx.error_if(result, (cosmo.w0 != -1.0) | (cosmo.wa != 0.0),
                        "dark energy other than a cosmological constant is emulated only with massive neutrinos "
                        f"(n_massive_nu = {EMULATORS.n_massive_nu})")


# from each model to the more general ones that also cover its cosmologies (with w0 = -1 or wa = 0 in their box)
_MORE_GENERAL = {"lcdm": ("lcdm",), "nu": ("nu", "nu_w", "nu_w0wa"), "nu_w": ("nu_w", "nu_w0wa"),
                 "nu_w0wa": ("nu_w0wa",)}


def available_model(cosmo, models):
    """The model of a family (models: a mapping or a collection of names) for this cosmology: choose_model's,
    or the most specific more general one the family has."""
    if not models:
        raise FileNotFoundError("this family of emulators has no models (is it trained?)")
    wanted = choose_model(cosmo)
    for name in _MORE_GENERAL[wanted]:
        if name in models:
            return name
    raise NotImplementedError(f"this cosmology needs the '{wanted}' model (or a more general one), and the family "
                              f"has only {sorted(models)}")


OUTSIDE_BOX = ("error", "nan")
_TRACED_MESSAGE = ("a parameter or redshift is outside the training box of this emulator (bp.emulator.describe shows "
                   "it); train one on a wider box, or load it with outside_box='nan' to get NaN there instead")


def guard_box(result, checks, outside_box="error"):
    """result, guarded by its emulator's box. checks: (label, value, lower, upper) per input, value a number or an
    array (redshifts). Outside the box: with outside_box="error" a ValueError naming the value (or, inside jit,
    vmap or grad, a run-time error from eqx.error_if); with "nan", NaN where it is outside (only the offending
    points under vmap), so that a sampler rejects them."""
    if outside_box not in OUTSIDE_BOX:
        raise ValueError(f"outside_box must be one of {OUTSIDE_BOX}")
    outside, traced = jnp.asarray(False), False
    for label, value, lower, upper in checks:
        value = np.asarray(value) if concrete(value) else value      # not jnp: inside jit it traces known values too
        bad = ((value < lower) | (value > upper)).any()
        if concrete(value):
            if outside_box == "error" and bool(bad):
                offending = np.unique(value[(value < lower) | (value > upper)])
                shown = ", ".join(f"{v:.4g}" for v in offending[:3]) + (", ..." if len(offending) > 3 else "")
                raise ValueError(f"{label} = {shown} is outside the training range [{lower:g}, {upper:g}] of this "
                                 "emulator; train one on a wider box and pass it to Cosmology (tutorials/emulation/"
                                 "04_train_your_own.ipynb shows how)")
        else:
            traced = True
        outside = outside | bad
    if outside_box == "nan":
        return jnp.where(outside, jnp.nan, result)
    return eqx.error_if(result, outside, _TRACED_MESSAGE) if traced else result
