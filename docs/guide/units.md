# Units and conventions

boltzemu uses CCL's units throughout, and there is **no $h$ in any unit**. Wavenumbers are in
$\mathrm{Mpc}^{-1}$, power spectra in $\mathrm{Mpc}^3$, distances in Mpc and masses in $M_\odot$. CLASS's
`classy.pk(k, z)` uses the same units, so boltzemu, CCL and CLASS can be compared number for number. The only
$h$ is in the definition of $\sigma_8$, the amplitude in spheres of radius $8\,h^{-1}\mathrm{Mpc}$, as in
every code.

!!! warning "Codes that use $h$"
    CAMB's `get_matter_power_spectrum`, many emulators and most papers give $k$ in $h\,\mathrm{Mpc}^{-1}$
    and $P$ in $h^{-3}\mathrm{Mpc}^3$. Their numbers differ from boltzemu's by powers of $h$: see
    [converting to units with $h$](#converting-to-units-with-h) below.

## What goes in

<div class="bz-nowrap" markdown>

| Quantity | boltzemu | CCL | Units |
|---|---|---|---|
| Densities | `omega_cdm`, `omega_b`, as $\Omega h^2$ | `Omega_c`, `Omega_b` | none |
| Hubble parameter | `h` | `h` | $H_0 / 100\ \mathrm{km\,s^{-1}\,Mpc^{-1}}$ |
| Amplitude | `sigma8` or `A_s` | `sigma8` or `A_s` | none |
| Spectral index | `n_s` | `n_s` | none |
| Neutrino masses | `m_nu`, the sum | `m_nu` | eV |
| Dark energy | `w0`, `wa` | `w0`, `wa` | none |
| Curvature | `Omega_k` | `Omega_k` | none |
| $N_\mathrm{eff}$ | `N_eff` | `Neff` | none |
| $T_\mathrm{CMB}$ | `T_CMB` | `T_CMB` | K |
| Wavenumbers | `k` | `k` | $\mathrm{Mpc}^{-1}$ |
| Time | `a` | `a` | none |
| Radii, separations | `R`, `r` | `R`, `r` | Mpc, comoving |
| Angles | `theta` | `theta` | degrees |
| Halo masses | `M` | `M` | $M_\odot$ |

</div>

The densities of `Cosmology` are physical, $\omega = \Omega h^2$, since that is what the emulators are trained
on; CCL's `Omega_c` and `Omega_b` are accepted instead, and `bp.to_ccl(cosmo)` makes the same cosmology in
pyccl. $A_s$ is the amplitude at $k = 0.05\ \mathrm{Mpc}^{-1}$; CCL's `m_nu` also takes a list of masses.

## The scale factor

As in CCL, everything takes the scale factor $a = 1/(1 + z)$, the functions and the methods of `Cosmology`
alike, with CCL's shapes:

<div class="bz-nowrap" markdown>

| | $P(k)$ at one time | $P(k)$ at several times |
|---|---|---|
| `cosmo.linear_matter_power(k, a)` | `a` a number: shape `(n_k,)` | `a` an array: shape `(n_a, n_k)` |
| `bp.linear_matter_power(cosmo, k, a)` | the same | the same |

</div>

They give the same numbers. Only the redshift distributions of tracers, `dndz=(z, n)`, are given in $z$, as in
CCL.

## What comes out

Each function has the same name and arguments in boltzemu (`bp.`) and in CCL (`ccl.`, with a `pyccl.Cosmology`).

<div class="bz-nowrap" markdown>

| Quantity | Function | Units |
|---|---|---|
| Linear $P(k)$ | `linear_matter_power(cosmo, k, a)` | $\mathrm{Mpc}^3$ |
| Nonlinear $P(k)$ | `nonlin_matter_power(cosmo, k, a)` | $\mathrm{Mpc}^3$ |
| Growth factor | `growth_factor(cosmo, a)` | none, $D(1) = 1$ |
| Growth rate | `growth_rate(cosmo, a)` | none |
| $\sigma(R)$, $\sigma_8$ | `sigmaR(cosmo, R, a)`, `sigma8(cosmo)` | none |
| $k_\mathrm{NL}$ | `kNL(cosmo, a)` | $\mathrm{Mpc}^{-1}$ |
| $E(a) = H/H_0$ | `h_over_h0(cosmo, a)` | none |
| Distances | `comoving_radial_distance(cosmo, a)`, and the others | Mpc |
| Distance modulus | `distance_modulus(cosmo, a)` | magnitudes |
| Times | `lookback_time(cosmo, a)`, `age_of_universe(cosmo, a)` | Gyr |
| Volume | `comoving_volume(cosmo, a)` | $\mathrm{Mpc}^3$ |
| $dV / da\, d\Omega$ | `comoving_volume_element(cosmo, a)` | $\mathrm{Mpc}^3\,\mathrm{sr}^{-1}$ |
| Densities | `rho_x(cosmo, a, species)` | $M_\odot\,\mathrm{Mpc}^{-3}$ |
| $\Sigma_\mathrm{crit}$ | `sigma_critical(cosmo, a_l, a_s)` | $M_\odot\,\mathrm{Mpc}^{-2}$ |
| $C_\ell$ | `angular_cl(cosmo, t1, t2, ell)` | the tracers' units |
| $w(\theta)$ | `correlation(cosmo, ell=, C_ell=, theta=)` | those of $C_\ell$ |
| $\xi(r)$ | `correlation_3d(cosmo, r, a)` | none |
| Mass function | `halos.MassFunc*` | $dn/d\log_{10}M$, $\mathrm{Mpc}^{-3}$ |
| Halo bias | `halos.HaloBias*` | none |
| Halo radius | `MassDef.get_radius(cosmo, M, a)` | Mpc, physical |
| NFW profile | `real`, `fourier` | $M_\odot\,\mathrm{Mpc}^{-3}$, $M_\odot$ |

</div>

The same quantities are methods of `Cosmology`, as in CCL: `cosmo.linear_matter_power(k, a)`, and so on. A few are
boltzemu's own:

<div class="bz-nowrap" markdown>

| Quantity | Method | Units |
|---|---|---|
| Transfer function | `cosmo.transfer(k, a)` | none, $T \to 1$ as $k \to 0$ |
| Hubble constant | `cosmo.H0` | $\mathrm{Mpc}^{-1}$, with $c = 1$ |

</div>

Galaxy counts, cosmic shear and CMB lensing are dimensionless, so their $C_\ell$ are too. The ISW tracer is a
temperature, in K (its kernel carries $T_\mathrm{CMB}$, as CCL's does), so its $C_\ell$ with another tracer is in
K and with itself in $\mathrm{K}^2$.

## Converting to units with $h$

To compare with a code that uses $h\,\mathrm{Mpc}^{-1}$:

$$
\begin{gathered}
k\,[h\,\mathrm{Mpc}^{-1}] = k\,[\mathrm{Mpc}^{-1}] / h, \\
P\,[h^{-3}\mathrm{Mpc}^3] = P\,[\mathrm{Mpc}^3] \times h^3, \\
\chi\,[h^{-1}\mathrm{Mpc}] = \chi\,[\mathrm{Mpc}] \times h, \\
M\,[h^{-1} M_\odot] = M\,[M_\odot] \times h.
\end{gathered}
$$

The other way round, to evaluate boltzemu at wavenumbers given in $h\,\mathrm{Mpc}^{-1}$:

```python
k_h = jnp.logspace(-3, 1, 200)                       # h/Mpc
pk_h = cosmo.linear_matter_power(k_h * cosmo.h, a) * cosmo.h**3   # (Mpc/h)^3
```

## Conventions that differ from CCL

The units are the same; a few defaults are not. `bp.to_ccl(cosmo)` passes boltzemu's `mass_split` and `T_ncdm` to
pyccl, so that the two compute the same thing.

<div class="bz-nowrap" markdown>

| | boltzemu | CCL |
|---|---|---|
| Densities | physical, $\omega = \Omega h^2$ | $\Omega$ |
| How $\sum m_\nu$ is shared, `mass_split` | `"equal"` | `"normal"` |
| Neutrino temperature, `T_ncdm` | $(4/11)^{1/3} (N_\mathrm{eff}/3)^{1/4} = 0.71637$ | 0.71611 |
| Matter of $P(k)$ and halos, `matter` | `"cb"`, cold dark matter and baryons | all matter |

</div>

Without massive neutrinos the matter choice makes no difference, and with the standard $N_\mathrm{eff}$ the
neutrino temperatures differ by 0.04%.
