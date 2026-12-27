"""The emissivity of the cosmic infrared background (Shang et al. 2012). See the `halos` package docstring."""

from typing import Callable

import equinox as eqx
import jax.numpy as jnp
import numpy as np

from boltzemu.constants import HALOS, PHYSICS
from boltzemu.jaxccl.halos.massdef import MassDef, _mass_def
from boltzemu.jaxccl.halos.profiles.base import HaloProfileCIB, ccl_shaped
from boltzemu.jaxccl.halos.profiles.matter import HaloProfileNFW

_CIB_X, _CIB_W = np.polynomial.legendre.leggauss(HALOS.cib_gauss_nodes)


class HaloProfileCIBShang12(HaloProfileCIB):
    r"""The CIB emissivity of Shang et al. (2012), as CCL's `HaloProfileCIBShang12`, at the observed frequency `nu_GHz`.

    $$
    j(k|M) = \frac{1}{4\pi} \left[L_c + L_s\, u(k|M)\right] S(\nu / a),
    $$

    with $u$ the normalised NFW profile. A (sub)halo of mass $m$ emits

    $$
    L(m, a) = L_0\, a^{-s_z}\, m\, G(\log_{10} m;\ \log_{10} M_\mathrm{eff}, \sigma_{\log_{10} M}),
    $$

    $G$ a normalised Gaussian; centrals emit above $M_\mathrm{min}$, satellites through the subhalo mass function of
    Tinker & Wetzel (2010). $S$ is a modified black body of temperature $T_0 a^{-\alpha}$ and index $\beta$, with a
    power law $\nu^{-\gamma}$ above its joining frequency, and $S = 1$ there. With the default $L_0$ the units are
    $\mathrm{Jy\,Mpc^{-1}\,sr^{-1}}$. Every parameter but `Mmin` is differentiable.
    """

    mass_def: MassDef = eqx.field(static=True, converter=_mass_def)
    concentration: Callable = eqx.field(static=True)
    nu_GHz: float  # noqa: N815 (CCL's names)
    alpha: float = 0.36
    T0: float = 24.4  # noqa: N815
    beta: float = 1.75
    gamma: float = 1.7
    s_z: float = 3.6
    log10Meff: float = 12.6  # noqa: N815
    siglog10M: float = 0.707  # noqa: N815
    Mmin: float = eqx.field(static=True, default=1e10)  # noqa: N815
    L0: float = 6.4e-8  # noqa: N815

    def spectrum(self, nu, a):
        r"""$S$ at the emitted frequency $\nu$ (GHz)."""
        x = PHYSICS.h_ghz_over_k_b * nu * a**self.alpha / self.T0
        q = self.beta + 3 + self.gamma
        x0 = q
        for _ in range(30):                         # d ln S / d ln x = -gamma at the join: x0 = q (1 - exp(-x0))
            x0 = q * (1 - jnp.exp(-x0))

        def black_body(y):
            return y ** (3 + self.beta) / jnp.expm1(y)

        below = black_body(jnp.minimum(x, x0)) / black_body(x0)
        return jnp.where(x <= x0, below, (x0 / x) ** self.gamma)

    def luminosity(self, log10_m, a):
        gauss = jnp.exp(-0.5 * ((log10_m - self.log10Meff) / self.siglog10M) ** 2) / np.sqrt(2 * np.pi)
        return self.L0 * a ** (-self.s_z) * 10.0**log10_m * gauss / self.siglog10M

    def central_luminosity(self, m, a):
        return jnp.where(m >= self.Mmin, self.luminosity(jnp.log10(m), a), 0.0)

    def dNsub_dlnM_TinkerWetzel10(self, Msub, Mparent):  # noqa: N802, N803 (CCL's names)
        r"""The subhalo mass function of Tinker & Wetzel (2010), per $\ln m_s$ (CCL's), masses in $M_\odot$:

        $$
        \frac{dN}{d\ln m_s} = 0.30\, x^{-0.7} e^{-9.9 x^{2.5}}, \qquad x = m_s / M.
        $$
        """
        ratio = jnp.asarray(Msub, dtype=float) / Mparent
        return 0.3 * ratio**-0.7 * jnp.exp(-9.9 * ratio**2.5)

    def satellite_luminosity(self, m, a):
        r"""The luminosity of the satellites of a halo of mass $m$:

        $$
        L_s(m) = \int_{M_\mathrm{min}}^{2.5\, m} \frac{dN}{d\ln m_s}\, L(m_s)\, d\ln m_s,
        $$

        beyond which the subhalo mass function is below $10^{-40}$.
        """
        low, high = np.log10(self.Mmin), jnp.log10(m) + np.log10(2.5)
        half = 0.5 * jnp.maximum(high - low, 0.0)[:, None]
        log10_sub = low + half * (jnp.asarray(_CIB_X)[None, :] + 1)
        subhalos = self.dNsub_dlnM_TinkerWetzel10(10.0**log10_sub, m[:, None])
        integral = jnp.sum(jnp.asarray(_CIB_W) * subhalos * self.luminosity(log10_sub, a), axis=1)
        return jnp.where(m >= self.Mmin, half[:, 0] * np.log(10) * integral, 0.0)

    def _parts(self, cosmo, k, m, a):
        """Centrals (n_m, 1) and satellites (n_m, n_k), without the spectrum."""
        m = jnp.atleast_1d(jnp.asarray(m, dtype=float))
        nfw = HaloProfileNFW(mass_def=self.mass_def, concentration=self.concentration)
        u = nfw.fourier(cosmo, k, m, a) / m[:, None]
        return self.central_luminosity(m, a)[:, None], self.satellite_luminosity(m, a)[:, None] * u

    @ccl_shaped
    def fourier(self, cosmo, k, M, a):  # noqa: N803 (CCL's names)
        m = M
        centrals, satellites = self._parts(cosmo, k, m, a)
        return (centrals + satellites) * self.spectrum(self.nu_GHz / a, a) / (4 * np.pi)

    @ccl_shaped
    def fourier_variance(self, cosmo, k, M, a, nu_other=None):  # noqa: N803 (CCL's names)
        r"""The pairs of emitters of one halo, without the centrals' self-pairs, between this frequency and `nu_other`
        (CCL's
        `Profile2ptCIB`): $2 L_c L_s u + (L_s u)^2$.
        """
        m = M
        centrals, satellites = self._parts(cosmo, k, m, a)
        nu_other = self.nu_GHz if nu_other is None else nu_other
        spectra = self.spectrum(self.nu_GHz / a, a) * self.spectrum(nu_other / a, a)
        return (2 * centrals * satellites + satellites**2) * spectra / (4 * np.pi) ** 2
