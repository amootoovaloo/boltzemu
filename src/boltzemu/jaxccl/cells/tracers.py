"""The tracers: what each holds (its redshift distribution and amplitudes) and its terms.

See the `cells` package docstring.
"""

from typing import Optional

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from boltzemu.constants import LIMBER
from boltzemu.jaxccl import distances


class _Averaged(eqx.Module):
    """CCL's `get_avg_weighted_a`, for every tracer."""

    def get_avg_weighted_a(self, cosmo):
        r"""The scale factor averaged over the radial kernel of each term (CCL's, which needs no cosmology: CCL's
        tracers hold one): shape (n_terms,). See `avg_weighted_a`."""
        from boltzemu.jaxccl.cells.kernels import avg_weighted_a  # noqa: PLC0415 (it builds the grid of this tracer)

        return avg_weighted_a(cosmo, self)


class WeakLensing(_Averaged):
    r"""Cosmic shear of sources, with optional intrinsic alignments (NLA).

    Attributes:
        z: Redshifts of the arrays.
        nz: Redshift distribution $n(z)$ (normalised inside).
        ia_amplitude: Intrinsic-alignment amplitude $A_\mathrm{IA}(z)$, or None.
        has_shear: False for the intrinsic alignments only.
        use_A_ia: CCL's name; if False the alignment kernel is $A_\mathrm{IA}(z)\, n(z) H(z)$ itself.
    """

    z: jax.Array
    nz: jax.Array
    ia_amplitude: Optional[jax.Array] = None
    has_shear: bool = eqx.field(static=True, default=True)
    use_A_ia: bool = eqx.field(static=True, default=True)  # noqa: N815 (CCL's name)


class NumberCounts(_Averaged):
    r"""Galaxy clustering, with optional magnification and redshift-space distortions.

    Attributes:
        z: Redshifts of the arrays.
        nz: Redshift distribution $n(z)$ (normalised inside).
        bias: Linear galaxy bias $b(z)$, or None for no density term (CCL's `bias=None`).
        magnification: Magnification bias $s(z) = d\log_{10} N / dm$, or None.
        rsd: Whether to include redshift-space distortions.
    """

    z: jax.Array
    nz: jax.Array
    bias: Optional[jax.Array]
    magnification: Optional[jax.Array] = None
    rsd: bool = eqx.field(static=True, default=False)


class CMBLensing(_Averaged):
    r"""The lensing convergence of the CMB, or of any single source plane.

    Attributes:
        z_source: Redshift of the source plane, $z_s$.
    """

    z_source: float = eqx.field(static=True, default=LIMBER.z_cmb_source)


class ISW(_Averaged):
    r"""The integrated Sachs-Wolfe temperature anisotropy, in kelvin.

    Attributes:
        z_max: Largest redshift of the structure that contributes.
    """

    z_max: float = eqx.field(static=True, default=LIMBER.isw_z_max)


class ZPower(_Averaged):
    r"""A tracer with the radial kernel $W = A (1 + z)^{-\alpha}$ for $z_\mathrm{min} \le z \le z_\mathrm{max}$.

    CCL's `Tracer.from_z_power`. The thermal SZ effect ($A = \sigma_T / m_e c^2$, with the electron-pressure
    spectrum) and the CIB ($A = 1$, with the emissivity spectrum) are of this form (`tSZTracer`, `CIBTracer`). Its
    spectrum is the one passed to `angular_cl` (`power=`, `p_of_k_a=`), typically a halo-model `HaloModelPk2D`.

    Attributes:
        amplitude: $A$.
        alpha: $\alpha$.
        z_min: Smallest redshift.
        z_max: Largest redshift.
    """

    amplitude: float = 1.0
    alpha: float = eqx.field(static=True, default=1.0)
    z_min: float = eqx.field(static=True, default=0.0)
    z_max: float = eqx.field(static=True, default=6.0)


class _Term(eqx.Module):
    """One term of a generic `Tracer`: a radial kernel and a transfer function (CCL's `add_tracer`)."""

    chi: Optional[jax.Array]  # kernel W(chi), zero outside chi; None: W = 1
    kernel: Optional[jax.Array]
    a_t: Optional[jax.Array]  # T_a(a), constant outside a
    t_a: Optional[jax.Array]
    lk_t: Optional[jax.Array]  # T_k(ln k), extrapolated by polynomials in ln k
    t_k: Optional[jax.Array]
    a_ka: Optional[jax.Array]  # T(a, ln k), not factorisable; T_a and T_k are then ignored
    lk_ka: Optional[jax.Array]
    t_ka: Optional[jax.Array]
    der_bessel: int = eqx.field(static=True, default=0)
    der_angles: int = eqx.field(static=True, default=0)
    is_logt: bool = eqx.field(static=True, default=False)
    extrap_order_lok: int = eqx.field(static=True, default=0)
    extrap_order_hik: int = eqx.field(static=True, default=2)
    matter: str = eqx.field(static=True, default="total")
    z_range: tuple = eqx.field(static=True, default=(0.0, LIMBER.z_cmb_source))

    def angular_factor(self, ell):
        r"""$f_\ell$: CCL's angular prefactor, divided by $\nu^2$ for `der_bessel` $= -1$ (as in Limber)."""
        ell = jnp.asarray(ell, dtype=float)
        if self.der_angles == 1:
            factor = ell * (ell + 1)
        elif self.der_angles == 2:
            factor = jnp.sqrt(jnp.clip((ell + 2) * (ell + 1) * ell * (ell - 1), 0.0))
        else:
            factor = jnp.ones_like(ell)
        return factor / (ell + 0.5) ** 2 if self.der_bessel == -1 else factor

    def radial(self, chi):
        """W(chi), zero outside the distances it is given at."""
        chi = jnp.asarray(chi, dtype=float)
        if self.chi is None:
            return jnp.ones_like(chi)
        return jnp.interp(chi, self.chi, self.kernel, left=0.0, right=0.0)

    def transfer(self, ln_k, a):
        """T(k, a) at matching arrays ln k and a (any common shape)."""
        ln_k, a = jnp.broadcast_arrays(jnp.asarray(ln_k, dtype=float), jnp.asarray(a, dtype=float))
        if self.t_ka is not None:
            flat_k, flat_a = ln_k.ravel(), a.ravel()
            values = jax.vmap(
                lambda row: _extrapolated(flat_k, self.lk_ka, row, self.extrap_order_lok, self.extrap_order_hik)
            )(self.t_ka)  # (n_a, n)
            log_t = jax.vmap(lambda column, at: jnp.interp(at, self.a_ka, column), in_axes=(1, 0))(
                values, flat_a
            ).reshape(ln_k.shape)
        else:
            log_t = jnp.zeros_like(ln_k) if self.is_logt else jnp.ones_like(ln_k)
            if self.t_a is not None:
                at_a = jnp.interp(a, self.a_t, self.t_a)
                log_t = log_t + at_a if self.is_logt else log_t * at_a
            if self.t_k is not None:
                at_k = _extrapolated(ln_k, self.lk_t, self.t_k, self.extrap_order_lok, self.extrap_order_hik)
                log_t = log_t + at_k if self.is_logt else log_t * at_k
        return jnp.exp(log_t) if self.is_logt else log_t

    @property
    def depends_on_k(self):
        return self.t_ka is not None or self.t_k is not None


def _extrapolated(x, xp, fp, order_low, order_high):
    """fp(xp) interpolated linearly at x, and continued beyond each end by the polynomial of the given order (0, 1
    or 2) with the end's value, slope and curvature from its two or three nearest points."""
    inside = jnp.interp(x, xp, fp)

    def continued(ends, values, order):
        step = x - ends[0]
        result = jnp.full_like(x, values[0])
        if order >= 1:
            slope = (values[1] - values[0]) / (ends[1] - ends[0])
            if order >= 2 and len(ends) > 2:
                slope_far = (values[2] - values[1]) / (ends[2] - ends[1])
                curvature = 2 * (slope_far - slope) / (ends[2] - ends[0])
                slope = slope - curvature * (ends[1] - ends[0]) / 2  # the slope at the end itself
                result = result + 0.5 * curvature * step**2
            result = result + slope * step
        return result

    low = continued(xp[:3], fp[:3], order_low)
    high = continued(xp[::-1][:3], fp[::-1][:3], order_high)
    return jnp.where(x < xp[0], low, jnp.where(x > xp[-1], high, inside))


@jax.tree_util.register_pytree_node_class
class Tracer:
    r"""A tracer of one's own, CCL's generic `Tracer`: a sum of terms, each added by `add_tracer`.

    Each term enters the angular spectrum through its radial kernel $W(\chi)$, its transfer function $T(k, a)$, the
    derivative of the Bessel function it carries (`der_bessel`) and its angular prefactor (`der_angles`). In the
    Limber approximation, with $\nu = \ell + 1/2$ and $k = \nu / r(\chi)$,

    $$
    \Delta_\ell(\chi) = f_\ell\, W(\chi)\, T(k, a(\chi)),
    $$

    and the spectrum of two tracers is

    $$
    \int d\chi\, \Delta^1_\ell \Delta^2_\ell\, P(k, z) / r^2.
    $$

    For `der_bessel` $= 1$ and $2$ the kernel is evaluated at the distances of $j_{\ell \pm 1}$ and $j_{\ell \pm 2}$
    (the recurrences of the Bessel functions, as for redshift-space distortions), scaled by the growth between the two
    distances. A tracer of one's own can be mixed with the shipped ones in `angular_cl` and in the covariances.

    Unlike CCL's, the transfer function is not multiplied into $\sqrt{P}$: $P$ is the cosmology's spectrum of the
    term's `matter` (`"total"`, CCL's, by default) or the one passed as `power=`. In a curved universe a kernel of the
    potential needs its own factor $k^2/(k^2 - 3K)$.

    Example:
        ```python
        tracer = bp.Tracer()
        tracer.add_tracer(cosmo, kernel=(chi, w), transfer_a=(a, b_of_a))
        cl = bp.angular_cl(cosmo, tracer, tracer, ell)
        ```
    """

    def __init__(self, terms=()):
        self.terms = list(terms)

    def tree_flatten(self):
        return (self.terms,), None

    @classmethod
    def tree_unflatten(cls, _, children):
        return cls(children[0])

    def add_tracer(
        self,
        cosmo,
        *,
        kernel=None,
        transfer_ka=None,
        transfer_k=None,
        transfer_a=None,
        der_bessel=0,
        der_angles=0,
        is_logt=False,
        extrap_order_lok=0,
        extrap_order_hik=2,
        matter="total",
    ):
        r"""Add one term, in place (CCL's signature).

        Args:
            cosmo: The cosmology: it sets the redshifts the kernel covers.
            kernel: $(\chi, W)$, $\chi$ in Mpc increasing; zero outside. None: $W = 1$.
            transfer_ka: $(a, \ln k, T)$, $T$ of shape (n_a, n_k), $k$ in $\mathrm{Mpc}^{-1}$; it replaces
                `transfer_k` and `transfer_a`.
            transfer_k: $(\ln k, T_k)$, the dependence on $k$ of a factorisable transfer function.
            transfer_a: $(a, T_a)$, its dependence on the scale factor; constant outside.
            der_bessel: -1 ($j_\ell(x)/x^2$), 0 ($j_\ell$), 1 ($j_\ell'$) or 2 ($j_\ell''$).
            der_angles: 0 (no prefactor), 1 ($\ell(\ell + 1)$) or 2 ($\sqrt{(\ell + 2)!/(\ell - 2)!}$).
            is_logt: Whether the transfer functions are given as their logarithms.
            extrap_order_lok: Order (0, 1, 2) of the polynomial in $\ln k$ below the wavenumbers given.
            extrap_order_hik: The same above them.
            matter: The spectrum of the term: `"total"` (all matter, CCL's) or `"cb"` (cold dark matter and baryons).

        Returns:
            The tracer itself.
        """
        if der_bessel not in (-1, 0, 1, 2):
            raise ValueError("der_bessel must be -1, 0, 1 or 2")
        if der_angles not in (0, 1, 2):
            raise ValueError("der_angles must be 0, 1 or 2")
        if matter not in ("total", "cb"):
            raise ValueError('matter must be "total" or "cb"')

        def arrays(values):
            return (None,) * 2 if values is None else tuple(jnp.asarray(v, dtype=float) for v in values)

        chi, w = arrays(kernel)
        a_t, t_a = arrays(transfer_a if transfer_ka is None else None)
        lk_t, t_k = arrays(transfer_k if transfer_ka is None else None)
        a_ka, lk_ka, t_ka = (
            (None,) * 3 if transfer_ka is None else tuple(jnp.asarray(v, dtype=float) for v in transfer_ka)
        )
        self.terms.append(
            _Term(
                chi,
                w,
                a_t,
                t_a,
                lk_t,
                t_k,
                a_ka,
                lk_ka,
                t_ka,
                der_bessel,
                der_angles,
                is_logt,
                extrap_order_lok,
                extrap_order_hik,
                matter,
                _kernel_range(cosmo, kernel),
            )
        )
        return self

    @classmethod
    def from_z_power(cls, cosmo, *, A, alpha, z_min=0.0, z_max=6.0, n_chi=1024):
        r"""CCL's `Tracer.from_z_power`: the kernel $A (1 + z)^{-\alpha}$ for $z_\mathrm{min} \le z \le z_\mathrm{max}$.

        A `ZPower`; `n_chi` is CCL's sampling, not needed here.
        """
        return ZPower(amplitude=A, alpha=float(alpha), z_min=float(z_min), z_max=float(z_max))

    def get_kernel(self, chi):
        r"""$W(\chi)$ of every term: shape (n_terms, *chi.shape)."""
        return jnp.stack([term.radial(chi) for term in self.terms])

    def get_transfer(self, lk, a):
        r"""$T(k, a)$ of every term at $\ln k$ (n_k,) and a number $a$: shape (n_terms, n_k)."""
        lk = jnp.asarray(lk, dtype=float)
        return jnp.stack([term.transfer(lk, jnp.full_like(lk, a)) for term in self.terms])

    def get_f_ell(self, ell):
        r"""The angular prefactor of every term (without the $1/\nu^2$ of `der_bessel` $= -1$): (n_terms, n_ell)."""
        ell = jnp.asarray(ell, dtype=float)
        return jnp.stack(
            [term.angular_factor(ell) * ((ell + 0.5) ** 2 if term.der_bessel == -1 else 1.0) for term in self.terms]
        )

    def get_bessel_derivative(self):
        return np.array([term.der_bessel for term in self.terms])

    def get_avg_weighted_a(self, cosmo):
        r"""The scale factor averaged over each term's kernel (CCL's): shape (n_terms,). See `avg_weighted_a`."""
        from boltzemu.jaxccl.cells.kernels import avg_weighted_a  # noqa: PLC0415 (it builds the grid of this tracer)

        return avg_weighted_a(cosmo, self)

    def get_angles_derivative(self):
        return np.array([term.der_angles for term in self.terms])


def _kernel_range(cosmo, kernel):
    """The redshifts (numbers) a kernel covers, for the grid of the Limber integral: (z_min, z_max, then the nodes on
    either side of each jump of the kernel, a change by more than `LIMBER.kernel_jump` of its largest value, where the
    grid must have points too); everything up to the CMB if the kernel is constant, or if the distances are not known
    when compiling."""
    if kernel is None:
        return (0.0, LIMBER.z_cmb_source)
    try:
        chi = np.asarray(jax.lax.stop_gradient(jnp.asarray(kernel[0], dtype=float)))
        w = np.asarray(jax.lax.stop_gradient(jnp.asarray(kernel[1], dtype=float)))
        steps = np.flatnonzero(np.abs(np.diff(w)) > LIMBER.kernel_jump * np.max(np.abs(w)))
        nodes = (
            np.unique(np.r_[0, len(chi) - 1, steps, steps + 1])
            if len(steps) <= LIMBER.kernel_jumps_max
            else (np.array([0, len(chi) - 1]))
        )
        a = np.asarray(jax.lax.stop_gradient(distances.scale_factor_of_chi(cosmo, jnp.asarray(chi[nodes]))))
    except (jax.errors.ConcretizationTypeError, jax.errors.TracerArrayConversionError):
        return (0.0, LIMBER.z_cmb_source)
    z = 1 / a - 1
    return (max(float(z[0]), 0.0), float(z[-1]), *(float(x) for x in z[1:-1]))
