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

Each function has the same name and arguments in boltzemu (`bp.`) and in CCL (`ccl.`, with a `pyccl.Cosmology`).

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

The methods of `Cosmology`, which CCL does not have:

| Quantity | Method | Units |
|---|---|---|
| Linear $P(k)$ | `cosmo.linear_power(k, z)` | $\mathrm{Mpc}^3$ |
| Nonlinear $P(k)$ | `cosmo.nonlinear_power(k, z)` | $\mathrm{Mpc}^3$ |
| Transfer function | `cosmo.transfer_function(k, z)` | none, $T \to 1$ as $k \to 0$ |
| Growth factor | `cosmo.growth_factor(z)` | none, $D = a$ in matter domination |
| Hubble constant | `cosmo.H0` | $\mathrm{Mpc}^{-1}$, with $c = 1$ |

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
