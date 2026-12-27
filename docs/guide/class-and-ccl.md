# CLASS, the emulators and CCL

The emulators reproduce CLASS run with the settings below. CCL can call the same CLASS
(`transfer_function="boltzmann_class"`), so the three can be compared number for number, provided every setting
matches. `bp.to_ccl(cosmo)` sets every parameter explicitly, because some of CCL's defaults differ from
boltzemu's.

!!! note "CCL's CLASS needs classy"
    `transfer_function="boltzmann_class"` is an option of pyccl, but pyccl does not install CLASS itself: install
    `classy` alongside it (`pip install classy`, or boltzemu's `class` extra, `uv sync --extra class`).

## The CLASS runs

<div class="bz-nowrap" markdown>

| | CLASS setting of the training runs |
|---|---|
| Version, precision | classy 3.4.5, CLASS's default precision |
| Spectrum | `output="mPk"`, `P_k_max_1/Mpc=60`, `z_max_pk=10` |
| Densities, Hubble | `omega_cdm`, `omega_b`, `h` |
| Primordial spectrum | `A_s` $= 2.1 \times 10^{-9}$, `n_s` $= 0.965$ |
| Massive neutrinos | `N_ncdm=3`, `m_ncdm` $= \sum m_\nu / 3$ each, `T_ncdm` $= 0.71637$ |
| Light species | `N_ur` $= N_\mathrm{eff} - N_\mathrm{ncdm} (T_\mathrm{ncdm}/T_0)^4$, $N_\mathrm{eff} = 3.044$ (none left) |
| CMB temperature | `T_cmb` $= 2.7255$ K |
| Dark energy | `Omega_Lambda=0`, `w0_fld`, `wa_fld` |
| Spectra kept | all matter, and cold dark matter with baryons (`cdmbar=True`) |

</div>

## The same universe in boltzemu and CCL

<div class="bz-nowrap" markdown>

| | boltzemu `Cosmology` | CCL `pyccl.Cosmology` |
|---|---|---|
| Linear $P(k)$ | `transfer_function="emulator"` | `transfer_function="boltzmann_class"` |
| Nonlinear $P(k)$ | halofit, the default; HMcode-2020 in JAX: `matter_power_spectrum="hmcode2020"`, `extra_parameters={"hmcode2020": {...}}` | `"camb"`, `{"camb": {...}}` (HMcode from CAMB); the same keys inside |
| Densities | `omega_cdm`, `omega_b` | `Omega_c` $= \omega_c / h^2$, `Omega_b` $= \omega_b / h^2$ |
| Hubble parameter | `h` | `h` |
| Amplitude | `sigma8` or `A_s` | `sigma8` or `A_s` |
| Spectral index | `n_s` | `n_s` |
| Neutrino masses | `m_nu`, `mass_split` (default `"normal"`, as CCL's; the emulators were trained on `"equal"`) | `m_nu`, `mass_split` |
| Their temperature | `T_ncdm`, default $0.71637$ | `T_ncdm`, default $0.71611$ (not passed on to CLASS) |
| Light species | `Neff=3.044` | `Neff=3.044` |
| CMB temperature | `T_CMB=2.7255` | `T_CMB=2.7255` |
| Dark energy | `w0`, `wa` | `w0`, `wa` |
| Curvature | `Omega_k` | `Omega_k` |
| Matter of $P(k)$ | `matter="total"`, the default (or `"cb"`) | all matter only |
| Baryons | `baryonic_effects=` | `baryonic_effects=` |
| Analytic fits | `"eisenstein_hu"`, `"eisenstein_hu_nowiggles"`, `"bbks"`, with $\sigma_8$ or $A_s$ | the same names, with $\sigma_8$ only |
| Emulators of others | `bp.CosmicemuMTIVPk()`, `bp.BaccoemuLinear()`, `bp.BaccoemuNonlinear()`, `bp.BaccoemuBaryons()`; `bp.halos.MassFuncBocquet20()`, `bp.halos.MassFuncNishimichi19()` | the same names under `ccl.` |
| Lagrangian PT | `bp.nl_pt.LagrangianPTCalculator`, velocileptors' calculation in JAX | `ccl.nl_pt.LagrangianPTCalculator` (velocileptors) |
| Hybrid Lagrangian bias | `bp.nl_pt.BaccoLbiasCalculator`, Baccoemu's networks in JAX | `ccl.nl_pt.BaccoLbiasCalculator` (baccoemu) |
| Tables | `bp.CosmologyCalculator(pk_linear=..., ...)`, the background from the parameters | `ccl.CosmologyCalculator`, background and growth may be tables |
| Methods | `cosmo.angular_cl(...)`, `cosmo["Omega_m"]`, `to_dict`, YAML | the same |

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
| `normal`, `inverted` | `mass_split="normal"` (the default) or `"inverted"` | $\sum m_\nu \ge 0.0593$ eV and $\ge 0.0995$ eV |
| `single` | `mass_split="single"` (one massive species) | as `nu` |
| `masses`, `two_masses` | a list of three, or two, masses | as `nu`, any shares of the sum |
| `neff` | $N_\mathrm{eff} \ne 3.044$, no massive neutrinos | $N_\mathrm{eff} \in [1.75, 4.75]$ |
| `neff_nu` | $N_\mathrm{eff} \ne 3.044$ or `T_ncdm` $\ne 0.71637$, with three massive species | the massless species $N_\mathrm{rel} = N_\mathrm{eff} - 3 (T_\mathrm{ncdm}/T_0)^4 \in [0, 2.21]$, `T_ncdm` $\in [0.685, 0.745]$ |
| `neff_single` | the same, with one massive species (in place of `single` plus `neff_nu`) | $N_\mathrm{rel} = N_\mathrm{eff} - (T_\mathrm{ncdm}/T_0)^4 \in [0.56, 3.90]$, `T_ncdm` as above |
| `neff_two_masses` | the same, with a list of two masses (in place of `two_masses` plus `neff_nu`) | $N_\mathrm{rel} = N_\mathrm{eff} - 2 (T_\mathrm{ncdm}/T_0)^4 \in [0, 3.05]$, any share of the sum |

</div>

Dark energy other than $\Lambda$ comes with massive neutrinos only. `uv run boltzemu-emulator describe default`
lists the same, from each emulator's `description.json`.

## Initialising each code

The same cosmology in CLASS (with the settings of the training runs), in boltzemu (the emulator) and in CCL
(running CLASS), for each model. First the parameters, shared by all:

```python
import numpy as np

omega_cdm = 0.12      # Omega_c h^2
omega_b = 0.0224      # Omega_b h^2
h = 0.67
n_s = 0.965
sigma8 = 0.81         # of all matter
m_nu = 0.1            # eV: three equal masses, as trained (nu, nu_w, nu_w0wa)
w0, wa = -0.9, -0.2   # w(a) = w0 + wa (1 - a)
Neff = 3.044
T_CMB = 2.7255        # K
T_ncdm = (4 / 11) ** (1 / 3) * (Neff / 3) ** (1 / 4)  # 0.71637

k = np.geomspace(1e-4, 50, 200)  # 1/Mpc
z = 1.0
a = 1 / (1 + z)
```

Then, for each model, the linear $P(k, a)$ in $\mathrm{Mpc}^3$ at $z = 1$ from each code. The amplitude is
$\sigma_8$ of all matter in the three, so that they agree to better than 0.1%; boltzemu's spectrum is then
that of all matter too (`matter="total"`), as CCL's and CLASS's are.

### $\Lambda$CDM

- Emulator: `lcdm`
- $\omega_\mathrm{cdm} \in [0.096, 0.144]$
- $\omega_b \in [0.0195, 0.0255]$
- $h \in [0.58, 0.82]$
- $\sum m_\nu = 0$, $w_0 = -1$, $w_a = 0$
- $n_s$ and $\sigma_8$ (or $A_s$): any value

=== "CLASS"

    ```python
    from classy import Class

    cosmo = Class()
    cosmo.set({
        "output": "mPk", "P_k_max_1/Mpc": 60, "z_max_pk": 10,
        "omega_cdm": omega_cdm, "omega_b": omega_b, "h": h,
        "n_s": n_s, "sigma8": sigma8, "T_cmb": T_CMB,
        "N_ur": Neff,
    })
    cosmo.compute()
    p_class = cosmo.get_pk_all(k, z, pk_output="linear")  # Mpc^3
    ```

=== "boltzemu"

    ```python
    import boltzemu as bp

    cosmo = bp.Cosmology(
        omega_cdm=omega_cdm, omega_b=omega_b, h=h, n_s=n_s, sigma8=sigma8,
        Neff=Neff, T_CMB=T_CMB, matter="total", transfer_function="emulator",
    )
    p_boltzemu = cosmo.linear_matter_power(k, a)  # Mpc^3
    ```

=== "CCL"

    ```python
    import pyccl as ccl

    cosmo = ccl.Cosmology(
        Omega_c=omega_cdm / h**2, Omega_b=omega_b / h**2, h=h, n_s=n_s, sigma8=sigma8,
        Neff=Neff, T_CMB=T_CMB, transfer_function="boltzmann_class",
    )
    p_ccl = ccl.linear_matter_power(cosmo, k, a)  # Mpc^3
    ```

### $\nu\Lambda$CDM

- Emulator: `nu`
- $\omega_\mathrm{cdm} \in [0.096, 0.144]$
- $\omega_b \in [0.0195, 0.0255]$
- $h \in [0.58, 0.82]$
- $\sum m_\nu \in [0.016, 0.544]$ eV, three equal masses
- $w_0 = -1$, $w_a = 0$
- $n_s$ and $\sigma_8$ (or $A_s$): any value

=== "CLASS"

    ```python
    from classy import Class

    cosmo = Class()
    cosmo.set({
        "output": "mPk", "P_k_max_1/Mpc": 60, "z_max_pk": 10,
        "omega_cdm": omega_cdm, "omega_b": omega_b, "h": h,
        "n_s": n_s, "sigma8": sigma8, "T_cmb": T_CMB,
        "N_ur": 0.0, "N_ncdm": 3,  # Neff carried by the massive species
        "m_ncdm": ",".join([str(m_nu / 3)] * 3),
        "T_ncdm": ",".join([str(T_ncdm)] * 3),
    })
    cosmo.compute()
    p_class = cosmo.get_pk_all(k, z, pk_output="linear")  # Mpc^3
    ```

=== "boltzemu"

    ```python
    import boltzemu as bp

    cosmo = bp.Cosmology(
        omega_cdm=omega_cdm, omega_b=omega_b, h=h, n_s=n_s, sigma8=sigma8,
        m_nu=m_nu, mass_split="equal",
        Neff=Neff, T_CMB=T_CMB, matter="total", transfer_function="emulator",
    )
    p_boltzemu = cosmo.linear_matter_power(k, a)  # Mpc^3
    ```

=== "CCL"

    ```python
    import pyccl as ccl

    cosmo = ccl.Cosmology(
        Omega_c=omega_cdm / h**2, Omega_b=omega_b / h**2, h=h, n_s=n_s, sigma8=sigma8,
        m_nu=m_nu, mass_split="equal", T_ncdm=T_ncdm,
        Neff=Neff, T_CMB=T_CMB, transfer_function="boltzmann_class",
    )
    p_ccl = ccl.linear_matter_power(cosmo, k, a)  # Mpc^3
    ```

### $\nu w$CDM

- Emulator: `nu_w`
- $\omega_\mathrm{cdm} \in [0.096, 0.144]$
- $\omega_b \in [0.0195, 0.0255]$
- $h \in [0.58, 0.82]$
- $\sum m_\nu \in [0.016, 0.544]$ eV, three equal masses
- $w_0 \in [-1.36, -0.64]$, $w_a = 0$
- $n_s$ and $\sigma_8$ (or $A_s$): any value

=== "CLASS"

    ```python
    from classy import Class

    cosmo = Class()
    cosmo.set({
        "output": "mPk", "P_k_max_1/Mpc": 60, "z_max_pk": 10,
        "omega_cdm": omega_cdm, "omega_b": omega_b, "h": h,
        "n_s": n_s, "sigma8": sigma8, "T_cmb": T_CMB,
        "N_ur": 0.0, "N_ncdm": 3,  # Neff carried by the massive species
        "m_ncdm": ",".join([str(m_nu / 3)] * 3),
        "T_ncdm": ",".join([str(T_ncdm)] * 3),
        "Omega_Lambda": 0.0, "w0_fld": w0, "wa_fld": 0.0,
    })
    cosmo.compute()
    p_class = cosmo.get_pk_all(k, z, pk_output="linear")  # Mpc^3
    ```

=== "boltzemu"

    ```python
    import boltzemu as bp

    cosmo = bp.Cosmology(
        omega_cdm=omega_cdm, omega_b=omega_b, h=h, n_s=n_s, sigma8=sigma8,
        m_nu=m_nu, mass_split="equal", w0=w0,
        Neff=Neff, T_CMB=T_CMB, matter="total", transfer_function="emulator",
    )
    p_boltzemu = cosmo.linear_matter_power(k, a)  # Mpc^3
    ```

=== "CCL"

    ```python
    import pyccl as ccl

    cosmo = ccl.Cosmology(
        Omega_c=omega_cdm / h**2, Omega_b=omega_b / h**2, h=h, n_s=n_s, sigma8=sigma8,
        m_nu=m_nu, mass_split="equal", T_ncdm=T_ncdm, w0=w0,
        Neff=Neff, T_CMB=T_CMB, transfer_function="boltzmann_class",
    )
    p_ccl = ccl.linear_matter_power(cosmo, k, a)  # Mpc^3
    ```

### $\nu w_0 w_a$CDM

- Emulator: `nu_w0wa`
- $\omega_\mathrm{cdm} \in [0.096, 0.144]$
- $\omega_b \in [0.0195, 0.0255]$
- $h \in [0.58, 0.82]$
- $\sum m_\nu \in [0.016, 0.544]$ eV, three equal masses
- $w_0 \in [-1.36, -0.64]$
- $w_a \in [-1.68, 0.48]$
- $n_s$ and $\sigma_8$ (or $A_s$): any value

=== "CLASS"

    ```python
    from classy import Class

    cosmo = Class()
    cosmo.set({
        "output": "mPk", "P_k_max_1/Mpc": 60, "z_max_pk": 10,
        "omega_cdm": omega_cdm, "omega_b": omega_b, "h": h,
        "n_s": n_s, "sigma8": sigma8, "T_cmb": T_CMB,
        "N_ur": 0.0, "N_ncdm": 3,  # Neff carried by the massive species
        "m_ncdm": ",".join([str(m_nu / 3)] * 3),
        "T_ncdm": ",".join([str(T_ncdm)] * 3),
        "Omega_Lambda": 0.0, "w0_fld": w0, "wa_fld": wa,
    })
    cosmo.compute()
    p_class = cosmo.get_pk_all(k, z, pk_output="linear")  # Mpc^3
    ```

=== "boltzemu"

    ```python
    import boltzemu as bp

    cosmo = bp.Cosmology(
        omega_cdm=omega_cdm, omega_b=omega_b, h=h, n_s=n_s, sigma8=sigma8,
        m_nu=m_nu, mass_split="equal", w0=w0, wa=wa,
        Neff=Neff, T_CMB=T_CMB, matter="total", transfer_function="emulator",
    )
    p_boltzemu = cosmo.linear_matter_power(k, a)  # Mpc^3
    ```

=== "CCL"

    ```python
    import pyccl as ccl

    cosmo = ccl.Cosmology(
        Omega_c=omega_cdm / h**2, Omega_b=omega_b / h**2, h=h, n_s=n_s, sigma8=sigma8,
        m_nu=m_nu, mass_split="equal", T_ncdm=T_ncdm, w0=w0, wa=wa,
        Neff=Neff, T_CMB=T_CMB, transfer_function="boltzmann_class",
    )
    p_ccl = ccl.linear_matter_power(cosmo, k, a)  # Mpc^3
    ```
