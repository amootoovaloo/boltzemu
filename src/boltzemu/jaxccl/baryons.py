r"""Baryonic feedback as a boost of the matter power spectrum (CCL's baryons):

$$
P_\mathrm{bar}(k, z) = f(k, z)\, P(k, z).
$$

```python
baryons = bp.baryons.VanDaalen19(fbar=0.7)
cl = bp.angular_cl(cosmo, shear, shear, ell, power=baryons)      # halofit times the boost
```

Each model is an Equinox module: a spectrum `(k, a, cosmo) -> P(k, a)`, called as CCL's `Pk2D`, that can be
passed as `p_of_k_a` (or `power`) to `angular_cl`, `angular_cl_matrix` and the correlation functions, and whose
parameters (`fbar`, `log10_mc`, ...) can be differentiated or vmapped like the cosmology's. `base` is the spectrum
that is boosted: halofit by default, or any such function. `boost_factor(cosmo, k, a)` is CCL's.

- `VanDaalen19`: van Daalen et al. (2019), fitted at $z = 0$ for $k \le 1\ h\,\mathrm{Mpc}^{-1}$; no redshift
  dependence.
- `Schneider15`: the baryonic correction model of Schneider & Teyssier (2015), as in CCL.

The formulas, constants and units ($k$ in $h\,\mathrm{Mpc}^{-1}$ inside the fits) are CCL's.
"""

import dataclasses
from typing import Callable, Optional

import equinox as eqx
import jax.numpy as jnp
import numpy as np

from boltzemu.constants import BARYONS
from boltzemu.jaxccl.pk2d import of_scale_factors

# default parameters, as CCL's: halo baryon fraction (van Daalen et al.); gas-ejection mass (M_sun), ratio of
# escape to ejection radii and stellar scale (h/Mpc) of Schneider & Teyssier
FBAR, LOG10_MC, ETA_B, K_S = BARYONS.fbar, float(np.log10(BARYONS.mc)), BARYONS.eta_b, BARYONS.k_s

# van Daalen et al. (2019), Table 2 (fits of the suppression at z = 0), as in CCL: (a, b, c, d, e)
_VAN_DAALEN_19 = {"500c": (2.215, 0.1276, 1.309, -5.99, -0.5107), "200c": (2.111, 0.0038, 1.371, -5.816, -0.4005)}


def _halofit(cosmo, k, z):
    """The spectrum a boost applies to by default: the cosmology's nonlinear one, before its own baryonic effects."""
    return cosmo._nonlinear_power_without_baryons(k, z)


class _Baryons(eqx.Module):
    """A boost of a power spectrum; subclasses define _boost(cosmo, k, z) of shape (n_z, *k.shape)."""

    def _boost(self, cosmo, k, z):
        raise NotImplementedError

    @classmethod
    def from_name(cls, name):
        """CCL's: the model called `name` ("Schneider15", "vanDaalen19", "BaccoemuBaryons"), as a constructor that
        takes CCL's arguments."""
        from boltzemu.jaxccl import baccoemu, names  # noqa: PLC0415 (they import this module)

        models = {
            "Schneider15": names.BaryonsSchneider15,
            "vanDaalen19": names.BaryonsvanDaalen19,
            "BaccoemuBaryons": baccoemu.BaccoemuBaryons,
            "BaryonsBaccoemu": baccoemu.BaryonsBaccoemu,
        }
        if name not in models:
            raise KeyError(f"no baryonic model called {name!r}; known: {sorted(models)}")
        return models[name]

    @classmethod
    def create_instance(cls, input_, **kwargs):
        """CCL's: a model from its name or its constructor, with CCL's arguments; a model is returned as it is."""
        if isinstance(input_, _Baryons):
            return input_
        return (cls.from_name(input_) if isinstance(input_, str) else input_)(**kwargs)

    def boost_factor(self, cosmo, k, a):
        r"""The boost $f(k, a)$, CCL's `boost_factor`: shaped like `k` for a number `a`, (n_a, *k.shape) for an
        array."""
        values = self._boost(cosmo, jnp.asarray(k, dtype=float), 1 / jnp.atleast_1d(jnp.asarray(a, dtype=float)) - 1)
        return values[0] if np.ndim(a) == 0 else values

    def include_baryonic_effects(self, cosmo, pk=None):
        r"""CCL's: the boosted spectrum of `pk`. For a `Pk2D`, as CCL, a `Pk2D` on its grid, the table times the
        boost; for a function `(k, a, cosmo) -> P` (or None, halofit), the model boosting it, called as
        `(k, a, cosmo)`."""
        from boltzemu.jaxccl.pk2d import Pk2D  # noqa: PLC0415

        if not isinstance(pk, Pk2D):
            return dataclasses.replace(self, base=pk)
        a, ln_k, p = pk.get_spline_arrays()
        p = p * self.boost_factor(cosmo, jnp.exp(ln_k), a)
        return Pk2D(
            a_arr=a,
            lk_arr=ln_k,
            pk_arr=jnp.log(p) if pk.is_logp else p,
            is_logp=pk.is_logp,
            extrap_order_lok=pk.extrap_order_lok,
            extrap_order_hik=pk.extrap_order_hik,
        )

    def __call__(self, k, a, cosmo):
        k = jnp.asarray(k, dtype=float)
        z = 1 / jnp.atleast_1d(jnp.asarray(a, dtype=float)) - 1
        base = _halofit(cosmo, k, z) if self.base is None else of_scale_factors(self.base, cosmo, k, 1 / (1 + z))
        values = base * self._boost(cosmo, k, z)
        return values[0] if np.ndim(a) == 0 else values


class VanDaalen19(_Baryons):
    r"""The boost of van Daalen et al. (2019); `mass_def` `"500c"` or `"200c"`. Called as `model(k, a, cosmo)`: the
    boosted spectrum (module docstring).

    $$
    \begin{gathered}
    f(k) = 1 - \frac{A\, e^{d f_\mathrm{bar} + e}}{(k/h)^{-a} + (k/h)^{-b} (c f_\mathrm{bar})^{b - a}}, \\
    A = 2^a + 2^b (c f_\mathrm{bar})^{b - a},
    \end{gathered}
    $$

    with $f_\mathrm{bar}$ the baryon fraction of halos in units of $\Omega_b / \Omega_m$.
    """

    name = "vanDaalen19"  # CCL's

    fbar: float = FBAR
    mass_def: str = eqx.field(static=True, default="500c")
    base: Optional[Callable] = eqx.field(static=True, default=None)

    def __check_init__(self):
        if self.mass_def not in _VAN_DAALEN_19:
            raise ValueError(f"mass_def must be one of {tuple(_VAN_DAALEN_19)} for van Daalen et al. (2019)")

    def _boost(self, cosmo, k, z):
        a, b, c, d, e = _VAN_DAALEN_19[self.mass_def]
        kh = jnp.asarray(k, dtype=float) / cosmo.h
        z = jnp.atleast_1d(jnp.asarray(z, dtype=float))
        numerator = 2**a + 2**b * (c * self.fbar) ** (b - a)
        denominator = kh ** (-a) + kh ** (-b) * (c * self.fbar) ** (b - a)
        boost = 1 - numerator / denominator * jnp.exp(d * self.fbar + e)
        return jnp.broadcast_to(boost, z.shape + kh.shape)


class Schneider15(_Baryons):
    r"""The baryonic correction model of Schneider & Teyssier (2015), $f = G(k, z)\, S(k)$. Called as
    `model(k, a, cosmo)`: the boosted spectrum (module docstring).

    The gas suppression and the stellar enhancement are

    $$
    \begin{gathered}
    G(k, z) = \frac{B(z)}{1 + (k/k_g)^3} + 1 - B(z), \\
    S(k) = 1 + \left(\frac{k}{k_s}\right)^2,
    \end{gathered}
    $$

    $$
    \begin{gathered}
    B(z) = \frac{0.105 \log_{10} M_c - 1.27}{1 + (z / 2.3)^{2.5}}, \\
    k_g = 0.7\, (1 - B)^4\, \eta_b^{-1.6},
    \end{gathered}
    $$

    with $k$, $k_g$ and $k_s$ in $h\,\mathrm{Mpc}^{-1}$, $M_c$ (`log10_mc`, in $M_\odot$) the mass scale of gas
    ejection, and $\eta_b$ the ratio of escape to ejection radii.
    """

    @property
    def log10Mc(self):
        """CCL's name for `log10_mc`."""
        return self.log10_mc

    def update_parameters(self, log10Mc=None, eta_b=None, k_s=None):
        """CCL's: change the parameters in place (None leaves one as it is)."""
        from boltzemu.jaxccl.compat import update_parameters  # noqa: PLC0415

        update_parameters(self, log10_mc=log10Mc, eta_b=eta_b, k_s=k_s)

    name = "Schneider15"  # CCL's

    log10_mc: float = LOG10_MC
    eta_b: float = ETA_B
    k_s: float = K_S
    base: Optional[Callable] = eqx.field(static=True, default=None)

    def _boost(self, cosmo, k, z):
        kh = jnp.asarray(k, dtype=float) / cosmo.h
        z = jnp.atleast_1d(jnp.asarray(z, dtype=float)).reshape((-1,) + (1,) * kh.ndim)
        b = (0.105 * self.log10_mc - 1.27) / (1 + (z / 2.3) ** 2.5)
        k_g = 0.7 * (1 - b) ** 4 * self.eta_b ** (-1.6)
        gas = b / (1 + (kh / k_g) ** 3) + 1 - b
        return gas * (1 + (kh / self.k_s) ** 2)


Baryons = _Baryons  # CCL's name of the base class


def __getattr__(name):
    """CCL's names in `pyccl.baryons`: `BaccoemuBaryons` and its older name `BaryonsBaccoemu` (in `jaxccl.baccoemu`),
    defined there, since that module imports this one."""
    if name in ("BaccoemuBaryons", "BaryonsBaccoemu"):
        from boltzemu.jaxccl import baccoemu  # noqa: PLC0415

        return getattr(baccoemu, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def BaryonsvanDaalen19(fbar=FBAR, mass_def="500c"):
    """CCL's name of van Daalen et al. (2019): `VanDaalen19`."""
    return VanDaalen19(fbar=fbar, mass_def=mass_def)


def BaryonsSchneider15(log10Mc=LOG10_MC, eta_b=ETA_B, k_s=K_S):
    """CCL's name of Schneider & Teyssier (2015): `Schneider15`."""
    return Schneider15(log10_mc=log10Mc, eta_b=eta_b, k_s=k_s)


BaryonsvanDaalen19.name, BaryonsSchneider15.name = "vanDaalen19", "Schneider15"  # CCL's class attributes
