r"""Linear halo bias $b(M)$, as a function of the peak height $\nu = \delta_c / \sigma(M)$. See the `halos` package
docstring."""


import equinox as eqx
import jax.numpy as jnp

from boltzemu.constants import PHYSICS
from boltzemu.jaxccl.halos.massdef import MassDef, MassDef200m, MassDefFof, _delta_c, _mass_def, sigma_m

# ------------------------------------------------------------------------------------------------------------
# halo bias


class _HaloBias(eqx.Module):
    """Linear halo bias b(M); subclasses define bsigma."""

    def bsigma(self, cosmo, sigma, a):
        raise NotImplementedError

    def __call__(self, cosmo, m, a):
        return self.bsigma(cosmo, sigma_m(cosmo, m, a), a)


class HaloBiasTinker10(_HaloBias):
    r"""The halo bias of Tinker et al. (2010)."""

    mass_def: MassDef = eqx.field(static=True, default=MassDef200m, converter=_mass_def)

    def bsigma(self, cosmo, sigma, a):
        nu = PHYSICS.delta_c_eds / sigma
        ld = jnp.log10(self.mass_def.delta_m(cosmo, a))
        xp = jnp.exp(-((4.0 / ld) ** 4.0))
        big_a = 1.0 + 0.24 * ld * xp
        big_c = 0.019 + 0.107 * ld + 0.19 * xp
        small_a = 0.44 * ld - 0.88
        nupa = nu**small_a
        return 1 - big_a * nupa / (nupa + PHYSICS.delta_c_eds**small_a) + 0.183 * nu**1.5 + big_c * nu**2.4


class HaloBiasSheth99(_HaloBias):
    r"""The halo bias of Sheth & Tormen (1999)."""

    mass_def: MassDef = eqx.field(static=True, default=MassDef200m, converter=_mass_def)
    use_delta_c_fit: bool = eqx.field(static=True, default=False)

    def bsigma(self, cosmo, sigma, a):
        delta_c = _delta_c(cosmo, a, self.use_delta_c_fit)
        anu2 = 0.707 * (delta_c / sigma) ** 2
        return 1 + (anu2 - 1 + 2 * 0.3 / (1 + anu2**0.3)) / delta_c


class HaloBiasSheth01(_HaloBias):
    r"""The halo bias of Sheth, Mo & Tormen (2001), for friends-of-friends masses."""

    mass_def: MassDef = eqx.field(static=True, default=MassDefFof, converter=_mass_def)

    def bsigma(self, cosmo, sigma, a):
        anu2 = 0.707 * (PHYSICS.delta_c_eds / sigma) ** 2
        anu2c = anu2**0.6
        t1 = 0.5 * (1.0 - 0.6) * (1.0 - 0.5 * 0.6)
        sqrt_a = 0.84083292038
        return 1 + (sqrt_a * anu2 * (1 + 0.5 / anu2c) - anu2c / (anu2c + t1)) / (sqrt_a * PHYSICS.delta_c_eds)


class HaloBiasBhattacharya11(_HaloBias):
    r"""The halo bias of Bhattacharya et al. (2011), for friends-of-friends masses."""

    mass_def: MassDef = eqx.field(static=True, default=MassDefFof, converter=_mass_def)

    def bsigma(self, cosmo, sigma, a):
        anu2 = 0.788 * a**0.01 * (PHYSICS.delta_c_eds / sigma) ** 2
        return 1 + (anu2 - 1.795 + 2 * 0.807 / (1 + anu2**0.807)) / PHYSICS.delta_c_eds
