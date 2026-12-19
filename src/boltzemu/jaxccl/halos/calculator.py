"""HMCalculator: integrals of halo properties over the mass function. See the halos package docstring."""

from typing import Callable

import equinox as eqx
import jax.numpy as jnp
import numpy as np

from boltzemu.constants import (
    HALO_LOG10_M_MAX,
    HALO_LOG10_M_MIN,
    HALO_N_M,
)
from boltzemu.jaxccl.halos.massdef import MassDef, MassDef200m, _mass_def, rho_m
from boltzemu.jaxccl.halos.profiles import Profile2pt, Profile2ptHOD

# ------------------------------------------------------------------------------------------------------------
# integrals over the mass function


def _simpson_weights(n, step):
    """Weights of scipy.integrate.simpson on n uniform points (for even n, Simpson on the first n - 1 points
    and the correction of the last interval scipy uses)."""
    w = np.zeros(n)
    odd = n if n % 2 else n - 1
    w[:odd] += np.r_[1, np.tile([4, 2], (odd - 3) // 2), 4, 1] * step / 3 if odd >= 3 else 0
    if n % 2 == 0:
        w[-1] += 5 * step / 12
        w[-2] += 2 * step / 3
        w[-3] -= step / 12
    return w


class HMCalculator(eqx.Module):
    """Integrals of halo properties over the mass function, as CCL's HMCalculator (Simpson's rule in log10 M,
    plus the low-mass correction of the module docstring)."""

    mass_function: Callable = eqx.field(static=True)
    halo_bias: Callable = eqx.field(static=True)
    mass_def: MassDef = eqx.field(static=True, default=MassDef200m, converter=_mass_def)
    log10M_min: float = eqx.field(static=True, default=HALO_LOG10_M_MIN)  # noqa: N815 (CCL's name)
    log10M_max: float = eqx.field(static=True, default=HALO_LOG10_M_MAX)  # noqa: N815 (CCL's name)
    nM: int = eqx.field(static=True, default=HALO_N_M)  # noqa: N815 (CCL's name)

    @property
    def log10_mass(self):
        return np.linspace(self.log10M_min, self.log10M_max, self.nM)

    @property
    def mass(self):
        return 10.0 ** self.log10_mass

    def _weights(self):
        return jnp.asarray(_simpson_weights(self.nM, (self.log10M_max - self.log10M_min) / (self.nM - 1)))

    def ingredients(self, cosmo, a):
        """(n(M), its low-mass correction, b(M), its correction) at one scale factor."""
        m, w, rho = jnp.asarray(self.mass), self._weights(), rho_m(cosmo)
        mf = self.mass_function(cosmo, m, a)
        mf0 = (rho - jnp.sum(w * mf * m)) / m[0]
        bf = self.halo_bias(cosmo, m, a)
        mbf0 = (rho - jnp.sum(w * mf * bf * m)) / m[0]
        return mf, mf0, bf, mbf0

    def _over_mf(self, values, mf, mf0):
        """int dlog10 M n(M) values(M) + mf0 values(M_min); M on the last axis."""
        return jnp.sum(self._weights() * mf * values, axis=-1) + mf0 * values[..., 0]

    def integrate_over_massfunc(self, func, cosmo, a):
        """int dlog10 M n(M) func(M)."""
        mf, mf0, _, _ = self.ingredients(cosmo, a)
        return self._over_mf(func(jnp.asarray(self.mass)), mf, mf0)

    def I_0_1(self, cosmo, k, a, prof):  # noqa: N802 (CCL's names)
        """int n(M) u(k|M) dlog10 M."""
        mf, mf0, _, _ = self.ingredients(cosmo, a)
        return self._over_mf(prof.fourier(cosmo, k, self.mass, a).T, mf, mf0)

    def I_1_1(self, cosmo, k, a, prof):  # noqa: N802
        """int n(M) b(M) u(k|M) dlog10 M."""
        mf, _, bf, mbf0 = self.ingredients(cosmo, a)
        return self._over_mf(prof.fourier(cosmo, k, self.mass, a).T, mf * bf, mbf0)

    def I_0_2(self, cosmo, k, a, prof, prof2=None, prof_2pt=None):  # noqa: N802
        """int n(M) <u1 u2>(k|M) dlog10 M (prof_2pt: see Profile2pt)."""
        mf, mf0, _, _ = self.ingredients(cosmo, a)
        return self._over_mf(self._product(cosmo, k, a, prof, prof2, prof_2pt), mf, mf0)

    def I_1_2(self, cosmo, k, a, prof, prof2=None, prof_2pt=None):  # noqa: N802
        """int n(M) b(M) <u1 u2>(k|M) dlog10 M."""
        mf, _, bf, mbf0 = self.ingredients(cosmo, a)
        return self._over_mf(self._product(cosmo, k, a, prof, prof2, prof_2pt), mf * bf, mbf0)

    def I_0_22(self, cosmo, k, a, prof, prof2=None, prof3=None, prof4=None, prof12_2pt=None,  # noqa: N802
               prof34_2pt=None):
        """int n(M) <u1 u2>(k1|M) <u3 u4>(k2|M) dlog10 M, shape (n_k2, n_k1) as CCL."""
        mf, mf0, _, _ = self.ingredients(cosmo, a)
        prof3 = prof if prof3 is None else prof3
        u12 = self._product(cosmo, k, a, prof, prof2, prof12_2pt)              # (n_k, n_M)
        u34 = self._product(cosmo, k, a, prof3, prof4 if prof4 is not None else prof2,
                            prof12_2pt if prof34_2pt is None else prof34_2pt)
        return self._over_mf(u12[None, :, :] * u34[:, None, :], mf, mf0)

    def _product(self, cosmo, k, a, prof, prof2, prof_2pt=None):
        """<u1 u2>(k|M), shape (n_k, n_M): prof_2pt's, or by default the HOD's variance for a galaxy profile with
        itself and the plain product otherwise."""
        prof2 = prof if prof2 is None else prof2
        if prof_2pt is None:
            prof_2pt = Profile2ptHOD() if prof2 is prof and hasattr(prof, "fourier_variance") else Profile2pt()
        return prof_2pt.fourier_2pt(cosmo, k, self.mass, a, prof, prof2).T
