"""The one-halo two-point profiles: two profiles in one halo. See the `halos` package docstring."""


import equinox as eqx

from boltzemu.jaxccl.halos.profiles.cib import HaloProfileCIBShang12


class Profile2pt(eqx.Module):
    r"""The one-halo two-point profile, $\langle u_1 u_2\rangle = (1 + r_\mathrm{corr})\, u_1 u_2$ (CCL's `Profile2pt`).

    `r_corr` correlates the scatter of the two profiles at fixed mass.
    """

    r_corr: float = 0.0

    def _pairs(self, cosmo, k, m, a, prof, prof2):
        """(1 + r_corr) u1(k) u2(k') for every pair of wavenumbers, as CCL's diag=False: shape (n_M, n_k', n_k), or
        (n_k', n_k) for one mass."""
        u1 = prof.fourier(cosmo, k, m, a)
        u2 = u1 if prof2 is None or prof2 is prof else prof2.fourier(cosmo, k, m, a)
        return (1 + self.r_corr) * u1[..., None, :] * u2[..., :, None]

    def fourier_2pt(self, cosmo, k, M, a, prof, prof2=None, diag=True):  # noqa: N803 (CCL's names)
        m = M
        if not diag:
            return self._pairs(cosmo, k, m, a, prof, prof2)
        u1 = prof.fourier(cosmo, k, m, a)
        u2 = u1 if prof2 is None or prof2 is prof else prof2.fourier(cosmo, k, m, a)
        return (1 + self.r_corr) * u1 * u2


class Profile2ptHOD(Profile2pt):
    r"""$\langle N_g (N_g - 1)\rangle u^2$ of a galaxy profile with itself, without the central-central self-pairs
    (CCL's
    `Profile2ptHOD`); for two different profiles, the plain product.
    """

    def fourier_2pt(self, cosmo, k, M, a, prof, prof2=None, diag=True):  # noqa: N803 (CCL's names)
        m = M
        if not diag:
            return self._pairs(cosmo, k, m, a, prof, prof2)
        if prof2 is None or prof2 is prof:
            return prof.fourier_variance(cosmo, k, m, a)
        return super().fourier_2pt(cosmo, k, m, a, prof, prof2)


class Profile2ptCIB(Profile2pt):
    r"""The CIB of one halo at two frequencies, without the centrals' self-pairs (CCL's `Profile2ptCIB`)."""

    def fourier_2pt(self, cosmo, k, M, a, prof, prof2=None, diag=True):  # noqa: N803 (CCL's names)
        m = M
        if not diag:
            return self._pairs(cosmo, k, m, a, prof, prof2)
        prof2 = prof if prof2 is None else prof2
        if not (isinstance(prof, HaloProfileCIBShang12) and isinstance(prof2, HaloProfileCIBShang12)):
            raise TypeError("both profiles must be HaloProfileCIBShang12")
        return prof.fourier_variance(cosmo, k, m, a, nu_other=prof2.nu_GHz)
