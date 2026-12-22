r"""`HMCalculator`: integrals of halo properties over the mass function. See the `halos` package docstring."""

from typing import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from boltzemu.constants import HALOS
from boltzemu.jaxccl import distances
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
    r"""Integrals of halo properties over the mass function, as CCL's `HMCalculator`.

    Simpson's rule in $\log_{10} M$, plus the low-mass correction of the package docstring. The integrals are named as
    CCL's: $I_{i,j}$ has $i$ powers of the bias and $j$ profiles.
    """

    mass_function: Callable = eqx.field(static=True)
    halo_bias: Callable = eqx.field(static=True)
    mass_def: MassDef = eqx.field(static=True, default=MassDef200m, converter=_mass_def)
    log10M_min: float = eqx.field(static=True, default=HALOS.log10_m_min)  # noqa: N815 (CCL's name)
    log10M_max: float = eqx.field(static=True, default=HALOS.log10_m_max)  # noqa: N815 (CCL's name)
    nM: int = eqx.field(static=True, default=HALOS.n_m)  # noqa: N815 (CCL's name)

    @property
    def log10_mass(self):
        return np.linspace(self.log10M_min, self.log10M_max, self.nM)

    @property
    def mass(self):
        return 10.0 ** self.log10_mass

    def _weights(self):
        return jnp.asarray(_simpson_weights(self.nM, (self.log10M_max - self.log10M_min) / (self.nM - 1)))

    def ingredients(self, cosmo, a):
        r"""$n(M)$, its low-mass correction, $b(M)$ and its correction, at one scale factor."""
        m, w, rho = jnp.asarray(self.mass), self._weights(), rho_m(cosmo)
        mf = self.mass_function(cosmo, m, a)
        mf0 = (rho - jnp.sum(w * mf * m)) / m[0]
        bf = self.halo_bias(cosmo, m, a)
        mbf0 = (rho - jnp.sum(w * mf * bf * m)) / m[0]
        return mf, mf0, bf, mbf0

    def _over_mf(self, values, mf, mf0):
        """int dlog10 M n(M) values(M) + mf0 values(M_min); M on the last axis."""
        return jnp.sum(self._weights() * mf * values, axis=-1) + mf0 * values[..., 0]

    def _products_over_mf(self, u1, u2, mf, mf0):
        """_over_mf of u1(k1|M) u2(k2|M) for every pair of k, shape (n_k2, n_k1), as one matrix product."""
        weights = (self._weights() * mf).at[0].add(mf0)
        return (u2 * weights) @ u1.T

    def integrate_over_massfunc(self, func, cosmo, a):
        r"""The integral of a function `func` $= f(M)$ over the mass function:

        $$
        \int n(M)\, f(M)\, d\log_{10} M.
        $$
        """
        mf, mf0, _, _ = self.ingredients(cosmo, a)
        return self._over_mf(func(jnp.asarray(self.mass)), mf, mf0)

    def I_0_1(self, cosmo, k, a, prof):  # noqa: N802 (CCL's names)
        r"""The mean of a profile over the mass function:

        $$
        I_{0,1}(k) = \int n(M)\, u(k|M)\, d\log_{10} M.
        $$
        """
        mf, mf0, _, _ = self.ingredients(cosmo, a)
        return self._over_mf(prof.fourier(cosmo, k, self.mass, a).T, mf, mf0)

    def I_1_1(self, cosmo, k, a, prof):  # noqa: N802
        r"""The bias-weighted mean of a profile:

        $$
        I_{1,1}(k) = \int n(M)\, b(M)\, u(k|M)\, d\log_{10} M.
        $$
        """
        mf, _, bf, mbf0 = self.ingredients(cosmo, a)
        return self._over_mf(prof.fourier(cosmo, k, self.mass, a).T, mf * bf, mbf0)

    def I_0_2(self, cosmo, k, a, prof, prof2=None, prof_2pt=None):  # noqa: N802
        r"""The one-halo integral of two profiles:

        $$
        I_{0,2}(k) = \int n(M) \langle u_1 u_2\rangle(k|M)\, d\log_{10} M,
        $$

        with $\langle u_1 u_2\rangle$ set by `prof_2pt` (see `Profile2pt`).
        """
        mf, mf0, _, _ = self.ingredients(cosmo, a)
        return self._over_mf(self._product(cosmo, k, a, prof, prof2, prof_2pt), mf, mf0)

    def I_1_2(self, cosmo, k, a, prof, prof2=None, prof_2pt=None):  # noqa: N802
        r"""The bias-weighted integral of two profiles:

        $$
        I_{1,2}(k) = \int n(M)\, b(M) \langle u_1 u_2\rangle(k|M)\, d\log_{10} M.
        $$
        """
        mf, _, bf, mbf0 = self.ingredients(cosmo, a)
        return self._over_mf(self._product(cosmo, k, a, prof, prof2, prof_2pt), mf * bf, mbf0)

    def I_0_22(self, cosmo, k, a, prof, prof2=None, prof3=None, prof4=None, prof12_2pt=None,  # noqa: N802
               prof34_2pt=None):
        r"""The one-halo integral of four profiles, of shape (n_k2, n_k1) as in CCL:

        $$
        I_{0,22}(k_1, k_2) = \int n(M) \langle u_1 u_2\rangle(k_1|M) \langle u_3 u_4\rangle(k_2|M)\, d\log_{10} M.
        $$
        """
        mf, mf0, _, _ = self.ingredients(cosmo, a)
        prof3 = prof if prof3 is None else prof3
        u12 = self._product(cosmo, k, a, prof, prof2, prof12_2pt)              # (n_k, n_M)
        u34 = self._product(cosmo, k, a, prof3, prof4 if prof4 is not None else prof2,
                            prof12_2pt if prof34_2pt is None else prof34_2pt)
        return self._products_over_mf(u12, u34, mf, mf0)

    def number_counts(self, cosmo, *, selection, a_min=HALOS.counts_a_min, a_max=1.0, na=128):
        r"""The number of halos per steradian that a survey selects.

        Args:
            cosmo: The cosmology.
            selection: A function $S(M, a)$ of the masses (n_M,) and a scale factor, written with `jax.numpy`: the
                probability that a halo is selected.
            a_min: Smallest scale factor.
            a_max: Largest scale factor.
            na: Scale factors of the integral.

        Returns:
            The number of halos per steradian.

        Notes:
            $$
            N = \int_{a_\mathrm{min}}^{a_\mathrm{max}} da\, \frac{dV}{da\, d\Omega} \int n(M, a)\, S(M, a)\, d\log_{10}
            M.
            $$

            For counts in bins of mass or redshift, call it once per bin: the edges in redshift are best given by
            `a_min`
            and `a_max`, and those in mass by smooth functions, such as the scatter of an observable.
        """
        a = jnp.linspace(a_min, a_max, na)
        m, w = jnp.asarray(self.mass), self._weights()

        def per_a(value):
            return jnp.sum(w * self.mass_function(cosmo, m, value) * selection(m, value))

        weights = jnp.asarray(_simpson_weights(na, 1.0)) * (a_max - a_min) / (na - 1)
        return jnp.sum(weights * distances.comoving_volume_element(cosmo, a) * jax.lax.map(per_a, a))

    def _product(self, cosmo, k, a, prof, prof2, prof_2pt=None):
        """<u1 u2>(k|M), shape (n_k, n_M): prof_2pt's, or by default the HOD's variance for a galaxy profile with
        itself and the plain product otherwise."""
        prof2 = prof if prof2 is None else prof2
        if prof_2pt is None:
            prof_2pt = Profile2ptHOD() if prof2 is prof and hasattr(prof, "fourier_variance") else Profile2pt()
        return prof_2pt.fourier_2pt(cosmo, k, self.mass, a, prof, prof2).T
