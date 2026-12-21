"""The halo-model power spectrum, trispectrum and super-sample response, their Tk3D tables and HaloModelPk2D
(see the halos package docstring)."""

from typing import Optional

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from boltzemu.constants import COVARIANCES
from boltzemu.jaxccl import covariances
from boltzemu.jaxccl.halos import profiles
from boltzemu.jaxccl.interpolation import cubic

# ------------------------------------------------------------------------------------------------------------
# power spectrum, trispectrum and super-sample response


def _linear(cosmo, k, a):
    return cosmo.linear_power(k, 1 / a - 1)[0]


def _spectrum(p_of_k_a):
    """The 2-halo spectrum as a function of (cosmo, k, a): linear by default, or (cosmo, k, z) -> P."""
    if p_of_k_a is None:
        return _linear
    return lambda cosmo, k, a: p_of_k_a(cosmo, k, jnp.atleast_1d(1 / a - 1))[0]


def _each_a(function, a):
    """function(a) for a number, or for each a of an array (stacked along a first axis). Compiled once and run
    as a loop (jax.lax.map), which keeps the memory of one scale factor at a time."""
    if np.ndim(a) == 0:
        return jax.jit(function)(jnp.asarray(a, dtype=float))
    return jax.jit(lambda values: jax.lax.map(function, values))(jnp.asarray(a, dtype=float))


def halomod_mean_profile_1pt(cosmo, hmc, k, a, prof):
    """int dlog10 M n(M) u(k|M) over the profile's normalisation: the mean of the field at k -> 0 (for example the
    mean electron pressure). Shape (n_a, n_k), or (n_k,) for a number a."""
    k = jnp.atleast_1d(jnp.asarray(k, dtype=float))
    return _each_a(lambda a: hmc.I_0_1(cosmo, k, a, prof) / prof.get_normalization(cosmo, a, hmc), a)


def halomod_bias_1pt(cosmo, hmc, k, a, prof):
    """int dlog10 M n(M) b(M) u(k|M) over the profile's normalisation: at k -> 0 the linear bias of a galaxy sample
    (HaloProfileHOD), 1 for matter. Shape (n_a, n_k), or (n_k,) for a number a."""
    k = jnp.atleast_1d(jnp.asarray(k, dtype=float))
    return _each_a(lambda a: hmc.I_1_1(cosmo, k, a, prof) / prof.get_normalization(cosmo, a, hmc), a)


def halomod_power_spectrum(cosmo, hmc, k, a, prof, *, prof2=None, prof_2pt=None, p_of_k_a=None, get_1h=True,
                           get_2h=True, smooth_transition=None, suppress_1h=None):
    """P(k, a) of the halo model: [I_1_1(prof) I_1_1(prof2) P_lin + I_0_2] / (rho1 rho2). smooth_transition
    (alpha(a)) and suppress_1h (k_star(a)) are CCL's options. Shape (n_a, n_k), or (n_k,) for a number a."""
    k = jnp.atleast_1d(jnp.asarray(k, dtype=float))
    prof2 = prof if prof2 is None else prof2
    spectrum = _spectrum(p_of_k_a)

    def one(a):
        norm = prof.get_normalization(cosmo, a, hmc) * prof2.get_normalization(cosmo, a, hmc)
        two_halo = 0.0
        if get_2h:
            i11 = hmc.I_1_1(cosmo, k, a, prof)
            i11_2 = i11 if prof2 is prof else hmc.I_1_1(cosmo, k, a, prof2)
            two_halo = spectrum(cosmo, k, a) * i11 * i11_2
        one_halo = 0.0
        if get_1h:
            one_halo = hmc.I_0_2(cosmo, k, a, prof, prof2, prof_2pt)
            if suppress_1h is not None:
                k_star = suppress_1h(a)
                one_halo = one_halo * (k / k_star) ** 4 / (1 + (k / k_star) ** 4)
        if smooth_transition is None:
            return (one_halo + two_halo) / norm
        alpha = smooth_transition(a)
        return (one_halo**alpha + two_halo**alpha) ** (1 / alpha) / norm

    return _each_a(one, a)


def halomod_trispectrum_1h(cosmo, hmc, k, a, prof, *, prof2=None, prof3=None, prof4=None, prof12_2pt=None,
                           prof34_2pt=None):
    """The 1-halo trispectrum T(k1, k2) = I_0_22 / (rho1 rho2 rho3 rho4): shape (n_a, n_k, n_k)."""
    k = jnp.atleast_1d(jnp.asarray(k, dtype=float))
    prof2 = prof if prof2 is None else prof2
    prof3 = prof if prof3 is None else prof3
    prof4 = prof2 if prof4 is None else prof4

    def one(a):
        norm = 1.0
        for p in (prof, prof2, prof3, prof4):
            norm = norm * p.get_normalization(cosmo, a, hmc)
        return hmc.I_0_22(cosmo, k, a, prof, prof2, prof3, prof4, prof12_2pt, prof34_2pt) / norm

    return _each_a(one, a)


def halomod_ssc_response(cosmo, hmc, k, a, prof, *, prof2=None, prof_2pt=None, p_of_k_a=None):
    """dP/d delta_b of the halo model (super-sample response), [(47/21 - (1/3) dlnP/dlnk) I_1_1 I_1_1 P + I_1_2]
    / (rho1 rho2): shape (n_a, n_k). For number-count profiles (the HOD), CCL's counterterm -(b1 + b2) P, with
    b the profile's large-scale bias I_1_1 / n, accounts for the response of the mean number density."""
    k = jnp.atleast_1d(jnp.asarray(k, dtype=float))
    prof2 = prof if prof2 is None else prof2
    spectrum = _spectrum(p_of_k_a)

    def one(a):
        norm = prof.get_normalization(cosmo, a, hmc) * prof2.get_normalization(cosmo, a, hmc)
        i11 = hmc.I_1_1(cosmo, k, a, prof)
        i11_2 = i11 if prof2 == prof else hmc.I_1_1(cosmo, k, a, prof2)
        ln_k = jnp.log(k)
        ln_p, slope = jax.jvp(lambda x: jnp.log(spectrum(cosmo, jnp.exp(x), a)), (ln_k,), (jnp.ones_like(ln_k),))
        p = jnp.exp(ln_p)
        response = ((47 / 21 - slope / 3) * i11 * i11_2 * p + hmc.I_1_2(cosmo, k, a, prof, prof2, prof_2pt)) / norm
        if prof.is_number_counts or prof2.is_number_counts:
            n1, n2 = prof.get_normalization(cosmo, a, hmc), prof2.get_normalization(cosmo, a, hmc)
            b1 = i11 / n1 if prof.is_number_counts else 0.0
            b2 = i11_2 / n2 if prof2.is_number_counts else 0.0
            spectrum_12 = (p * i11 * i11_2 + hmc.I_0_2(cosmo, k, a, prof, prof2, prof_2pt)) / (n1 * n2)
            response = response - (b1 + b2) * spectrum_12
        return response

    return _each_a(one, a)


def _tk3d_grids(lk_arr, a_arr):
    """Default grids of the Tk3D tables (COVARIANCES.tk3d_*: 64 scale factors 0.1 <= a <= 1, 160 wavenumbers
    1e-4 <= k <= 1e2 1/Mpc; covariances within 0.5% of CCL's with finer grids)."""
    a = np.linspace(COVARIANCES.tk3d_a_min, 1.0, COVARIANCES.tk3d_n_a) if a_arr is None else np.sort(np.asarray(a_arr,
                                                                                                                dtype=float))
    if lk_arr is None:
        return a, np.log(np.logspace(np.log10(COVARIANCES.tk3d_k_min), np.log10(COVARIANCES.tk3d_k_max),
                                     COVARIANCES.tk3d_n_k))
    return a, np.asarray(lk_arr, dtype=float)


def halomod_Tk3D_1h(cosmo, hmc, prof, *, prof2=None, prof3=None, prof4=None, prof12_2pt=None,  # noqa: N802
                    prof34_2pt=None, lk_arr=None, a_arr=None):
    """The 1-halo trispectrum as a Tk3D (for covariances.angular_cl_cov_cNG), interpolated in ln T."""
    a, ln_k = _tk3d_grids(lk_arr, a_arr)
    table = halomod_trispectrum_1h(cosmo, hmc, np.exp(ln_k), a, prof, prof2=prof2, prof3=prof3, prof4=prof4,
                                   prof12_2pt=prof12_2pt, prof34_2pt=prof34_2pt)
    return covariances.Tk3D(a=jnp.asarray(a), ln_k=jnp.asarray(ln_k), table=jnp.log(jnp.swapaxes(table, 1, 2)),
                            is_log=True)


def halomod_Tk3D_SSC(cosmo, hmc, prof, *, prof2=None, prof3=None, prof4=None, prof12_2pt=None,  # noqa: N802
                     prof34_2pt=None, p_of_k_a=None, lk_arr=None, a_arr=None):
    """The super-sample response product dP12/d delta_b dP34/d delta_b as a factorised Tk3D (for
    covariances.angular_cl_cov_SSC). Interpolated in ln (dP/d delta_b) for matter profiles, whose response is
    positive; linearly when a profile counts galaxies (with the counterterm the response changes sign)."""
    a, ln_k = _tk3d_grids(lk_arr, a_arr)
    k = np.exp(ln_k)
    response12 = halomod_ssc_response(cosmo, hmc, k, a, prof, prof2=prof2, prof_2pt=prof12_2pt, p_of_k_a=p_of_k_a)
    prof3 = prof if prof3 is None else prof3
    prof4 = (prof2 if prof2 is not None else prof3) if prof4 is None else prof4
    same = prof3 is prof and prof4 is (prof if prof2 is None else prof2)
    two34 = prof12_2pt if prof34_2pt is None else prof34_2pt
    response34 = response12 if same and prof34_2pt is None else halomod_ssc_response(
        cosmo, hmc, k, a, prof3, prof2=prof4, prof_2pt=two34, p_of_k_a=p_of_k_a)
    counts = any(p is not None and p.is_number_counts for p in (prof, prof2, prof3, prof4))
    if counts:
        return covariances.Tk3D(a=jnp.asarray(a), ln_k=jnp.asarray(ln_k), pk1=response12, pk2=response34)
    return covariances.Tk3D(a=jnp.asarray(a), ln_k=jnp.asarray(ln_k), pk1=jnp.log(response12),
                            pk2=jnp.log(response34), is_log=True)



class HaloModelPk2D(eqx.Module):
    """A halo-model P(k, a) tabulated on (a, ln k): a function (cosmo, k, z) -> P(k, z) for angular_cl(..., power=)
    or p_of_k_a=. ln P is interpolated in a and ln k, cubic as CCL's splines (linear if P changes sign, where
    ln |P| is singular); beyond the k of the table it continues linearly in ln k, a power law. The table belongs to
    the cosmology it was computed for; the cosmo argument is ignored."""

    a: jax.Array
    ln_k: jax.Array
    ln_p: jax.Array                    # ln |P|
    sign: Optional[jax.Array] = None   # of P, where it may be negative (the shear of satellites); None: positive

    def __call__(self, cosmo, k, z):
        z = jnp.atleast_1d(jnp.asarray(z, dtype=float))
        ln_k = jnp.log(jnp.asarray(k, dtype=float))
        a, x = 1 / (1 + z), ln_k.ravel()

        def linear(table):
            at_a = jax.vmap(lambda column: jnp.interp(a, self.a, column), in_axes=1, out_axes=1)(table)
            return jax.vmap(lambda row: profiles._interp_extrapolated(x, self.ln_k, row))(at_a)

        smooth = cubic(x, self.ln_k, cubic(a, self.a, self.ln_p).T).T
        inside = (x >= self.ln_k[0]) & (x <= self.ln_k[-1])
        values = jnp.where(inside, smooth, linear(self.ln_p))
        if self.sign is not None:
            one_sign = jnp.all(self.sign == self.sign[0, 0])
            values = jnp.where(one_sign, values, linear(self.ln_p))
            sign = jnp.clip(linear(self.sign), -1.0, 1.0)
            return (jnp.exp(values) * sign).reshape(z.shape + ln_k.shape)
        return jnp.exp(values).reshape(z.shape + ln_k.shape)


def halomod_Pk2D(cosmo, hmc, prof, *, prof2=None, prof_2pt=None, p_of_k_a=None, get_1h=True, get_2h=True,  # noqa: N802
                 lk_arr=None, a_arr=None, smooth_transition=None, suppress_1h=None):
    """The halo-model P(k, a) of halomod_power_spectrum as a HaloModelPk2D (CCL's halomod_Pk2D), on the grids of
    the Tk3D tables unless given."""
    a, ln_k = _tk3d_grids(lk_arr, a_arr)
    p = halomod_power_spectrum(cosmo, hmc, np.exp(ln_k), a, prof, prof2=prof2, prof_2pt=prof_2pt, p_of_k_a=p_of_k_a,
                               get_1h=get_1h,
                               get_2h=get_2h, smooth_transition=smooth_transition, suppress_1h=suppress_1h)
    return HaloModelPk2D(a=jnp.asarray(a), ln_k=jnp.asarray(ln_k), ln_p=jnp.log(jnp.abs(p)), sign=jnp.sign(p))
