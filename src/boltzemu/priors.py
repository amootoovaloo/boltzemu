"""Parameter ranges, defined once: MCMC priors, network training ranges and input checks.

The networks are only valid inside their training ranges, and those are derived from PRIORS
here. If PRIORS change, the derived ranges change too, and the stored networks refuse to load
until they are retrained (see boltzemu.emulation.growth), so a prior can never silently reach
outside what a network has seen.
"""

import math

# flat priors on the sampled parameters (a typical MCMC box)
PRIORS = {
    "omega_cdm": (0.10, 0.14),
    "omega_b": (0.020, 0.025),
    "h": (0.60, 0.80),
    "n_s": (0.90, 1.00),
    "sigma8": (0.60, 1.00),
    "m_nu": (0.06, 0.50),            # sum of the neutrino masses, eV (3 degenerate species)
    "w0": (-1.30, -0.70),            # dark-energy equation of state today, w(a) = w0 + wa (1 - a)
    "wa": (-1.50, 0.30),             # its evolution; w0 + wa < 0 over the whole training box (no
}                                    # dark energy that behaves like matter at early times)


def omega_m_bounds(priors=PRIORS):
    """Smallest and largest Omega_m = (omega_cdm + omega_b) / h^2 inside the prior box."""
    lo = (priors["omega_cdm"][0] + priors["omega_b"][0]) / priors["h"][1] ** 2
    hi = (priors["omega_cdm"][1] + priors["omega_b"][1]) / priors["h"][0] ** 2
    return lo, hi


def _outward(lo, hi, step=0.05):
    """Widen [lo, hi] to multiples of step, so the network has a margin beyond the prior."""
    return round(math.floor(lo / step) * step, 10), round(math.ceil(hi / step) * step, 10)


# training ranges of the growth network: the prior's Omega_m range, widened to multiples of 0.05,
# and the prior on h (which sets Omega_r), widened by 10% of its width on each side
GROWTH_OMEGA_M_RANGE = _outward(*omega_m_bounds())
GROWTH_H_RANGE = (round(PRIORS["h"][0] - 0.1 * (PRIORS["h"][1] - PRIORS["h"][0]), 10),
                  round(PRIORS["h"][1] + 0.1 * (PRIORS["h"][1] - PRIORS["h"][0]), 10))


# the emulators and their inputs: LCDM (3D), massive neutrinos (4D), massive neutrinos and a constant w (5D),
# massive neutrinos and w(a) = w0 + wa (1 - a) (6D). n_s and sigma8 (or A_s) are never inputs: they act
# analytically. The growth networks have one model each too (inputs: see boltzemu.emulation.growth).
EMULATOR_MODELS = {
    "lcdm": ("omega_cdm", "omega_b", "h"),
    "nu": ("omega_cdm", "omega_b", "h", "m_nu"),
    "nu_w": ("omega_cdm", "omega_b", "h", "m_nu", "w0"),
    "nu_w0wa": ("omega_cdm", "omega_b", "h", "m_nu", "w0", "wa"),
}

# training boxes of the emulators: the prior widened by 10% of its width on each side, since
# emulators are least accurate at the edges of their training box
EMULATOR_RANGES = {name: (round(PRIORS[name][0] - 0.1 * (PRIORS[name][1] - PRIORS[name][0]), 10),
                          round(PRIORS[name][1] + 0.1 * (PRIORS[name][1] - PRIORS[name][0]), 10))
                   for name in ("omega_cdm", "omega_b", "h", "m_nu", "w0", "wa")}


# the growth networks: one per model, on the scale factor and these inputs (Omega_cb = (omega_cdm + omega_b)
# / h^2 is all the growth sees of omega_cdm and omega_b); neutrino mass and dark energy over the
# emulators' training boxes
GROWTH_MODELS = {
    "lcdm": ("omega_cb", "h"),
    "nu": ("omega_cb", "h", "m_nu"),
    "nu_w": ("omega_cb", "h", "m_nu", "w0"),
    "nu_w0wa": ("omega_cb", "h", "m_nu", "w0", "wa"),
}
GROWTH_RANGES = {"omega_cb": GROWTH_OMEGA_M_RANGE, "h": GROWTH_H_RANGE,
                 **{name: EMULATOR_RANGES[name] for name in ("m_nu", "w0", "wa")}}


def in_prior(**params):
    """True if every given parameter lies inside its prior."""
    return all(PRIORS[name][0] <= value <= PRIORS[name][1] for name, value in params.items())


def check_range(name, value, bounds):
    """Raise a clear error if a value lies outside the range a network was trained on."""
    lo, hi = bounds
    if not lo <= float(value) <= hi:
        raise ValueError(f"{name} = {float(value):.4g} is outside the training range [{lo}, {hi}]; "
                         "widen PRIORS in boltzemu/priors.py and retrain the network")
