"""The electron pressure of the generalised NFW profile (the thermal SZ effect). See the `halos` package docstring."""


import equinox as eqx
import jax.numpy as jnp
import numpy as np
from scipy import integrate

from boltzemu.constants import HALOS
from boltzemu.interpolation import linear_extrapolated
from boltzemu.jaxccl import distances
from boltzemu.jaxccl.halos.massdef import MassDef, _mass_def
from boltzemu.jaxccl.halos.profiles.base import HaloProfilePressure, _trailing, ccl_shaped


def _gnfw_fourier_table(c500, alpha, beta, gamma, q_min, q_max, n_q, x_out):
    """F(q) = int x^2 f(x) sin(q x) / (q x) dx of the GNFW shape f(x), from x = 1e-4 to x_out, on n_q log-spaced q
    (scipy's Fourier quadrature, as CCL; computed once per shape)."""
    def shape(x):
        return (c500 * x) ** (-gamma) * (1 + (c500 * x) ** alpha) ** (-(beta - gamma) / alpha)

    q = np.geomspace(q_min, q_max, n_q)
    table = np.array([integrate.quad(lambda x: shape(x) * x, 1e-4, x_out, weight="sin", wvar=qq)[0] / qq for qq in q])
    return np.log(q), table




class HaloProfilePressureGNFW(HaloProfilePressure):
    r"""The electron pressure of the generalised NFW profile (Arnaud et al. 2010), as CCL's `HaloProfilePressureGNFW`.

    The defaults are those of Planck 2013 XX. In physical $\mathrm{eV\,cm^{-3}}$,

    $$
    \begin{gathered}
    P_e(r) = C P_0\, h_{70}^{p_h} \left(c_{500} x\right)^{-\gamma} \left[1 + (c_{500} x)^\alpha\right]^{(\gamma -
    \beta)/\alpha}, \\
    x = \frac{r}{R_{500c}},
    \end{gathered}
    $$

    $$
    C = 1.65\, h_{70}^2\, E(z)^{8/3} \left(\frac{h_{70}\, b_M M}{3 \times 10^{14} M_\odot}\right)^{2/3 + \alpha_P},
    $$

    with $R_{500c}$ that of the biased mass $b_M M$ (`mass_bias`) and $p_h$ = `P0_hexp`. `fourier(cosmo, k, m, a)` is
    $4\pi R^3 C F(kR)$, with $F$ tabulated once per shape (`c500`, `alpha`, `beta`, `gamma` and `x_out` are static) and
    interpolated in $\ln kR$; `real` and `projected` give $P_e(r)$ and its integral along the line of sight (the
    Compton $y$ of a cluster, up to a factor). `P0`, `alpha_P`, `mass_bias` and `P0_hexp` are differentiable.
    """

    mass_def: MassDef = eqx.field(static=True, converter=_mass_def)
    mass_bias: float = 0.8
    P0: float = 6.41  # noqa: N815 (CCL's names)
    c500: float = eqx.field(static=True, default=1.81)
    alpha: float = eqx.field(static=True, default=1.33)
    alpha_P: float = 0.12  # noqa: N815
    beta: float = eqx.field(static=True, default=4.13)
    gamma: float = eqx.field(static=True, default=0.31)
    P0_hexp: float = -1.0  # noqa: N815
    qrange: tuple = eqx.field(static=True, default=(1e-3, 1e3))
    nq: int = eqx.field(static=True, default=128)
    x_out: float = eqx.field(static=True, default=np.inf)

    def form_factor(self, x):
        return (self.c500 * x) ** (-self.gamma) * (1 + (self.c500 * x) ** self.alpha) ** (
            -(self.beta - self.gamma) / self.alpha)

    def _norm(self, cosmo, m, a):
        h70 = cosmo.h / 0.7
        mass_term = (h70 * m * self.mass_bias / 3e14) ** (2 / 3 + self.alpha_P)
        return self.P0 * h70**self.P0_hexp * 1.65 * h70**2 * mass_term * distances.h_over_h0(cosmo, a) ** (8 / 3)

    def _radius(self, cosmo, m, a):
        return self.mass_def.get_radius(cosmo, m * self.mass_bias, a) / a                 # comoving

    def _edge(self, cosmo, m, a):
        return min(self.x_out, HALOS.projection_reach) * self._radius(cosmo, m, a)

    def _real_at(self, cosmo, r, m, a):
        return _trailing(self._norm(cosmo, m, a), r) * self.form_factor(r / _trailing(self._radius(cosmo, m, a), r))

    @ccl_shaped
    def fourier(self, cosmo, k, M, a):  # noqa: N803 (CCL's names)
        m = M
        m = jnp.atleast_1d(jnp.asarray(m, dtype=float))
        k = jnp.atleast_1d(jnp.asarray(k, dtype=float))
        ln_q, table = _gnfw_fourier_table(self.c500, self.alpha, self.beta, self.gamma, *self.qrange, self.nq,
                                          self.x_out)
        radius = self._radius(cosmo, m, a)
        f = linear_extrapolated(jnp.log(k[None, :] * radius[:, None]), jnp.asarray(ln_q), jnp.asarray(table))
        return (4 * np.pi * radius**3 * self._norm(cosmo, m, a))[:, None] * f
