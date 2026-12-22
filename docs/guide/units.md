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

| Parameter | boltzemu | CCL | Units |
|---|---|---|---|
| Cold dark matter | `omega_cdm` $= \Omega_c h^2$ (or `Omega_c`) | `Omega_c` | none |
| Baryons | `omega_b` $= \Omega_b h^2$ (or `Omega_b`) | `Omega_b` | none |
| Hubble parameter | `h` | `h` | $H_0 / (100\ \mathrm{km\,s^{-1}\,Mpc^{-1}})$ |
| Amplitude | `sigma8` or `A_s` | `sigma8` or `A_s` | none; $A_s$ at $k = 0.05\ \mathrm{Mpc}^{-1}$ |
| Spectral index | `n_s` | `n_s` | none |
| Neutrino masses | `m_nu`, the sum | `m_nu`, the sum or a list | eV |
| Dark energy | `w0`, `wa` | `w0`, `wa` | none |
| Curvature | `Omega_k` | `Omega_k` | none |
| Neutrino species | `N_eff` | `Neff` | none |
| CMB temperature | `T_CMB` | `T_CMB` | K |
| Wavenumbers | `k` | `k` | $\mathrm{Mpc}^{-1}$ |
| Time | `z` (methods of `Cosmology`), `a` (CCL's functions) | `a` | none |
| Separations, radii | `r`, `R` | `r`, `R` | Mpc, comoving |
| Angles | `theta` | `theta` | degrees |
| Halo masses | `M` | `M` | $M_\odot$ |

The densities of `Cosmology` are physical, $\omega = \Omega h^2$, since that is what the emulators are trained
on; CCL's `Omega_c` and `Omega_b` are accepted instead, and `bp.to_ccl(cosmo)` makes the same cosmology in
pyccl.

## Redshift or scale factor

The two ways of calling boltzemu take different time variables and return different shapes:

| | Time | $P(k)$ at one time | $P(k)$ at several times |
|---|---|---|---|
| `cosmo.linear_power(k, z)` | redshift $z$ | shape `(1, n_k)` | shape `(n_z, n_k)` |
| `bp.linear_matter_power(cosmo, k, a)` | scale factor $a$ | shape `(n_k,)`, as CCL | shape `(n_a, n_k)` |

They give the same numbers: `cosmo.linear_power(k, 1.0)[0]` equals `bp.linear_matter_power(cosmo, k, 0.5)`.

## What comes out

| Quantity | boltzemu | CCL | Units |
|---|---|---|---|
| Linear $P(k)$ | `cosmo.linear_power(k, z)`, `bp.linear_matter_power(cosmo, k, a)` | `ccl.linear_matter_power(c, k, a)` | $\mathrm{Mpc}^3$ |
| Nonlinear $P(k)$ | `cosmo.nonlinear_power(k, z)`, `bp.nonlin_matter_power(cosmo, k, a)` | `ccl.nonlin_matter_power(c, k, a)` | $\mathrm{Mpc}^3$ |
| Transfer function | `cosmo.transfer_function(k, z)` | none | none, $T \to 1$ as $k \to 0$ |
| Growth factor | `bp.growth_factor(cosmo, a)` | `ccl.growth_factor(c, a)` | none, $D(a = 1) = 1$ |
| Growth rate | `bp.growth_rate(cosmo, a)` | `ccl.growth_rate(c, a)` | none |
| $\sigma(R)$, $\sigma_8$ | `bp.sigmaR(cosmo, R, a)`, `bp.sigma8(cosmo)` | `ccl.sigmaR(c, R, a)`, `ccl.sigma8(c)` | none |
| Nonlinear scale | `bp.kNL(cosmo, a)` | `ccl.kNL(c, a)` | $\mathrm{Mpc}^{-1}$ |
| Expansion rate | `bp.h_over_h0(cosmo, a)` | `ccl.h_over_h0(c, a)` | none, $E = H/H_0$ |
| Hubble constant | `cosmo.H0` | none | $\mathrm{Mpc}^{-1}$ ($c = 1$) |
| Distances | `bp.comoving_radial_distance(cosmo, a)`, and the others | the same names | Mpc |
| Distance modulus | `bp.distance_modulus(cosmo, a)` | `ccl.distance_modulus(c, a)` | magnitudes |
| Times | `bp.lookback_time(cosmo, a)`, `bp.age_of_universe(cosmo, a)` | the same names | Gyr |
| Volume | `bp.comoving_volume(cosmo, a)` | `ccl.comoving_volume(c, a)` | $\mathrm{Mpc}^3$ |
| Volume element | `bp.comoving_volume_element(cosmo, a)` | `ccl.comoving_volume_element(c, a)` | $\mathrm{Mpc}^3\,\mathrm{sr}^{-1}$ per unit $a$ |
| Densities | `bp.rho_x(cosmo, a, species)` | `ccl.rho_x(c, a, species)` | $M_\odot\,\mathrm{Mpc}^{-3}$ |
| Critical surface density | `bp.sigma_critical(cosmo, a_l, a_s)` | `ccl.sigma_critical(c, a_l, a_s)` | $M_\odot\,\mathrm{Mpc}^{-2}$ |
| Angular spectra | `bp.angular_cl(cosmo, t1, t2, ell)` | `ccl.angular_cl(c, t1, t2, ell)` | the product of the tracers' units |
| Angular correlations | `bp.correlation(cosmo, ell=, C_ell=, theta=)` | `ccl.correlation(...)` | those of $C_\ell$ |
| 3D correlations | `bp.correlation_3d(cosmo, r, a)` | `ccl.correlation_3d(c, r, a)` | none |
| Mass function | `bp.halos.MassFunc*` | `ccl.halos.MassFunc*` | $dn/d\log_{10}M$ in $\mathrm{Mpc}^{-3}$ |
| Halo bias | `bp.halos.HaloBias*` | `ccl.halos.HaloBias*` | none |
| Halo radii | `MassDef.get_radius(cosmo, M, a)` | the same | Mpc, physical |
| NFW profile | `real`, `fourier` | the same | $M_\odot\,\mathrm{Mpc}^{-3}$, $M_\odot$ |

Galaxy counts, cosmic shear and CMB lensing are dimensionless, so their $C_\ell$ are too. The ISW tracer is a
temperature, in K (its kernel carries $T_\mathrm{CMB}$, as CCL's does), so its $C_\ell$ with another tracer is in
K and with itself in $\mathrm{K}^2$.

## Converting to units with h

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
pk_h = cosmo.linear_power(k_h * cosmo.h, z) * cosmo.h**3   # (Mpc/h)^3
```

## Conventions that differ from CCL

The units are the same; a few defaults are not. `bp.to_ccl(cosmo)` passes boltzemu's `mass_split` and `T_ncdm` to
pyccl, so that the two compute the same thing.

| | boltzemu | CCL |
|---|---|---|
| Densities given | physical, $\omega = \Omega h^2$ (CCL's also accepted) | $\Omega$ |
| How $\sum m_\nu$ is shared, `mass_split` | `"equal"` | `"normal"` |
| Neutrino temperature, `T_ncdm` | $(4/11)^{1/3} (N_\mathrm{eff}/3)^{1/4} = 0.71637$ | 0.71611 |
| Matter of $P(k)$ and halos, `matter` | `"cb"`, cold dark matter and baryons | all matter |
| Time of the `Cosmology` methods | $z$ | $a$ |

Without massive neutrinos the matter choice makes no difference, and with the standard $N_\mathrm{eff}$ the
neutrino temperatures differ by 0.04%.
