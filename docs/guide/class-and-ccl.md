# CLASS, the emulators and CCL

The emulators reproduce CLASS run with the settings below. CCL can call the same CLASS
(`transfer_function="boltzmann_class"`), so the three can be compared number for number, provided every setting
matches. `bp.to_ccl(cosmo)` sets every parameter explicitly, because some of CCL's defaults differ from
boltzemu's.

!!! note "CCL's CLASS needs classy"
    `transfer_function="boltzmann_class"` is an option of pyccl, but pyccl does not install CLASS itself: install
    `classy` alongside it (`pip install classy`, or boltzemu's `class` extra, `uv sync --extra class`). Without it,
    see [without classy](#without-classy).

## The CLASS runs

<div class="bz-nowrap" markdown>

| | CLASS setting of the training runs |
|---|---|
| Version, precision | classy 3.4.5, CLASS's default precision |
| Spectrum | `output="mPk"`, `P_k_max_1/Mpc=60`, `z_max_pk=10` |
| Densities, Hubble | `omega_cdm`, `omega_b`, `h` |
| Primordial spectrum | `A_s` $= 2.1 \times 10^{-9}$, `n_s` $= 0.965$ |
| Massive neutrinos | `N_ncdm=3`, `m_ncdm` $= \sum m_\nu / 3$ each, `T_ncdm` $= 0.71637$ |
| Light species | `N_ur` $= N_\mathrm{eff} (1 - N_\mathrm{ncdm}/3)$, $N_\mathrm{eff} = 3.044$ |
| CMB temperature | `T_cmb` $= 2.7255$ K |
| Dark energy | `Omega_Lambda=0`, `w0_fld`, `wa_fld` |
| Spectra kept | all matter, and cold dark matter with baryons (`cdmbar=True`) |

</div>

## The same universe in boltzemu and CCL

<div class="bz-nowrap" markdown>

| | boltzemu `Cosmology` | CCL `pyccl.Cosmology` |
|---|---|---|
| Linear $P(k)$ | `transfer_function="emulator"` | `transfer_function="boltzmann_class"` |
| Nonlinear $P(k)$ | halofit, the default | `matter_power_spectrum="halofit"` |
| Densities | `omega_cdm`, `omega_b` | `Omega_c` $= \omega_c / h^2$, `Omega_b` $= \omega_b / h^2$ |
| Hubble parameter | `h` | `h` |
| Amplitude | `sigma8` or `A_s` | `sigma8` or `A_s` |
| Spectral index | `n_s` | `n_s` |
| Neutrino masses | `m_nu`, `n_massive_nu=3` | `m_nu`, `mass_split="equal"` |
| Their temperature | from `N_eff`: $0.71637$ | `T_ncdm=0.71637` (not passed on to CLASS) |
| Light species | `N_eff=3.044` | `Neff=3.044` |
| CMB temperature | `T_CMB=2.7255` | `T_CMB=2.7255` |
| Dark energy | `w0`, `wa` | `w0`, `wa` |
| Curvature | `Omega_k` | `Omega_k` |
| Matter of $P(k)$ | `matter="total"` (or `"cb"`) | all matter only |

</div>

The amplitude and $n_s$ are fixed in the training runs because the emulators learn the transfer function, which
depends on neither: boltzemu multiplies it by the primordial spectrum of the cosmology at hand. Curvature and
$T_\mathrm{CMB}$ need no emulator of their own (see [the cosmology](cosmology.md)).

## The emulators and their boxes

The model is chosen from the cosmology. Outside its box an emulator refuses, also inside `jit`.

<div class="bz-nowrap" markdown>

| Model | Used when | Parameters and ranges |
|---|---|---|
| `lcdm` | $\sum m_\nu = 0$, $w_0 = -1$, $w_a = 0$ | $\omega_c \in [0.096, 0.144]$, $\omega_b \in [0.0195, 0.0255]$, $h \in [0.58, 0.82]$ |
| `nu` | $\sum m_\nu > 0$, $w_0 = -1$, $w_a = 0$ | the above, and $\sum m_\nu \in [0.016, 0.544]$ eV |
| `nu_w` | $w_a = 0$ | the above, and $w_0 \in [-1.36, -0.64]$ |
| `nu_w0wa` | otherwise | the above, and $w_a \in [-1.68, 0.48]$ |

</div>

<div class="bz-nowrap" markdown>

| Correction | Used when | Range |
|---|---|---|
| `normal`, `inverted` | `mass_split="normal"` or `"inverted"` | $\sum m_\nu \ge 0.0593$ eV and $\ge 0.0995$ eV |
| `single` | `mass_split="single"` (one massive species) | as `nu` |
| `n_eff`, `n_eff_nu` | $N_\mathrm{eff} \ne 3.044$ | $N_\mathrm{eff} \in [1.75, 4.75]$ |

</div>

Dark energy other than $\Lambda$ comes with massive neutrinos only. `uv run boltzemu-emulator describe default`
lists the same, from each emulator's `description.json`.

## Before comparing

- **The matter.** boltzemu's default is `matter="cb"`, cold dark matter and baryons; CCL's spectrum is that of all
  matter. With massive neutrinos, compare `matter="total"`.
- **The amplitude.** Normalise with `sigma8`. With massive neutrinos the $A_s$ normalisation is approximate (1.6%
  for $\sum m_\nu = 0.1$ eV), and CCL's `sigma8` is that of all matter, as is boltzemu's with
  `matter="total"`.
- **The neutrinos.** CCL's defaults are `mass_split="normal"` and `T_ncdm=0.71611`; the emulators assume three
  equal masses and $T_\mathrm{ncdm} = 0.71637$. Without `bp.to_ccl`, pass both. CCL's call to CLASS, however, does
  not pass `T_ncdm` on, so CLASS uses its own default there, 0.71611.
- **Beyond the box.** Outside the ranges above, and beyond $k = 50\ \mathrm{Mpc}^{-1}$ or $z = 10$, the emulators
  do not reproduce CLASS; CCL with `boltzmann_class` runs CLASS itself, for any parameters.

## Comparing with CCL

```python
import numpy as np
import pyccl as ccl
import boltzemu as bp

cosmo = bp.Cosmology(omega_cdm=0.12, omega_b=0.0224, h=0.67, n_s=0.965, sigma8=0.81,
                     m_nu=0.1, n_massive_nu=3, transfer_function="emulator",
                     matter="total")  # (1)!
c = bp.to_ccl(cosmo, matter_power_spectrum="halofit")  # (2)!

k = np.geomspace(1e-4, 50, 200)
p_boltzemu = cosmo.linear_matter_power(k, 1.0)
p_ccl = ccl.linear_matter_power(c, k, 1.0)
```

1. CCL's spectrum is that of all matter, massive neutrinos included.
2. The same as `pyccl.Cosmology(Omega_c=0.12 / 0.67**2, Omega_b=0.0224 / 0.67**2, h=0.67, n_s=0.965,
   sigma8=0.81, m_nu=0.1, mass_split="equal", Neff=3.044, T_CMB=2.7255, T_ncdm=0.71637, w0=-1, wa=0,
   Omega_k=0, transfer_function="boltzmann_class", matter_power_spectrum="halofit")`.

Normalised by $\sigma_8$, from $k = 10^{-4}$ to $50\ \mathrm{Mpc}^{-1}$ at $z = 0$ and 1, the largest
differences are:

<div class="bz-nowrap" markdown>

| Model | Emulator against CLASS | CCL against CLASS | Emulator against CCL |
|---|---|---|---|
| `lcdm` | 0.01% | 0.03% | 0.03% |
| `nu` ($\sum m_\nu = 0.1$ eV) | 0.02% | 0.07% | 0.07% |
| `nu_w0wa` ($w_0 = -0.9$, $w_a = -0.2$) | 0.06% | 0.07% | 0.08% |

</div>

The 0.03% of CCL against CLASS is CCL's interpolation of its table of $P(k, z)$. With massive neutrinos the rest
comes from the neutrino temperature that CCL does not pass on to CLASS: against CLASS run with CLASS's default,
CCL is within 0.03% again.

## Without classy

Two comparisons need no CLASS at all:

- **CCL on boltzemu's spectrum.** `bp.ccl_calculator(cosmo)` is a `pyccl.CosmologyCalculator` on the emulated
  linear and nonlinear $P(k, z)$, so that every function of CCL (angular spectra, the halo model, covariances)
  runs on the emulators and can be compared with boltzemu's own
  ([the emulators in CCL](../tutorials/jaxccl/08_emulators_in_ccl.ipynb)).
- **The analytic fit.** For a cosmology with `transfer_function="eisenstein_hu"`, `bp.to_ccl` chooses CCL's
  `"eisenstein_hu"`: the two compute the same fit, without the emulators.
