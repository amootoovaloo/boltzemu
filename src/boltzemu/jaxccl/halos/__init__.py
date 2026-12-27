r"""The halo model (CCL's halos): mass definitions, mass functions, halo bias, concentrations, profiles, and the
halo-model power spectrum, trispectrum and super-sample response.

```python
hmc = bp.halos.HMCalculator(mass_function=bp.halos.MassFuncTinker08(mass_def="200m"),
                            halo_bias=bp.halos.HaloBiasTinker10(mass_def="200m"),
                            mass_def="200m")
nfw = bp.halos.HaloProfileNFW(mass_def="200m",
                              concentration=bp.halos.ConcentrationDuffy08(mass_def="200m"))
pk = bp.halos.halomod_power_spectrum(cosmo, hmc, k, a, nfw)
tk = bp.halos.halomod_Tk3D_cNG(cosmo, hmc, nfw)       # for bp.angular_cl_cov_cNG
n = hmc.number_counts(cosmo, selection=lambda m, a: m > 1e14)   # per steradian
g = nfw.shear(cosmo, r, m, a_lens=0.7, a_source=0.4)  # lensing by one halo
hod = bp.halos.HaloProfileHOD(mass_def="200m",
                              concentration=bp.halos.ConcentrationDuffy08(mass_def="200m"))
p_gg = bp.halos.halomod_Pk2D(cosmo, hmc, hod)         # for bp.angular_cl(..., p_of_k_a=p_gg)
```

**Units and conventions** are CCL's: masses in $M_\odot$ (not $h^{-1} M_\odot$), $k$ in $\mathrm{Mpc}^{-1}$,
comoving distances in Mpc. Mass definitions are `MassDef` objects or their names (`"200m"`, `"200c"`, `"500c"`, `"vir"`,
`"fof"`). The mass function is $dn/d\log_{10} M$ in $\mathrm{Mpc}^{-3}$,

$$
\frac{dn}{d\log_{10} M} = f(\sigma) \frac{\bar\rho_m}{M} \left|\frac{d\ln\sigma}{d\log_{10} M}\right|,
$$

with $\sigma(M)$ of the linear spectrum at the Lagrangian radius

$$
R = \left(\frac{3M}{4\pi\bar\rho_m}\right)^{1/3},
$$

$\bar\rho_m$ the comoving matter density today. Integrals over mass run over $\log_{10} M$ on `HALOS.n_m` points from
`HALOS.log10_m_min` to `HALOS.log10_m_max` (Simpson's rule, as CCL), plus CCL's low-mass correction: the mass, and
mass-weighted bias, the grid misses is assigned to halos at the lowest mass, so that
$\int n M\, d\log_{10} M = \bar\rho_m$ and $\int n b M\, d\log_{10} M = \bar\rho_m$.

**Galaxies** (`HaloProfileHOD`) pair with themselves through their variance $\langle N_g (N_g - 1)\rangle u^2$ by
default, which CCL gives only with `prof_2pt=Profile2ptHOD()` (its default is the plain product $u^2$); `prof_2pt`,
`prof12_2pt` and `prof34_2pt` take `Profile2pt` or `Profile2ptHOD`, as in CCL.

**Matter** is the spectrum of `cosmo.matter`, as everywhere in boltzemu: `"total"` (the default; all matter, as in
CCL) or `"cb"` (cold dark matter and baryons, the matter that falls into halos). $\bar\rho_m$ and $\Omega_m(a)$
are those of the same matter. Without massive neutrinos the two agree.

Everything is JAX on fixed grids, so `jit` and `grad` apply to the cosmological parameters. The package follows
CCL's layout: `massdef`, `hmfunc` (mass functions), `hbias` (halo bias), `concentration`, `profiles`, `calculator`
(`HMCalculator`), `pk` (spectra, the one-halo trispectrum, the super-sample response, `Tk3D` tables,
`HaloModelPk2D`) and `pk_4pt` (the trispectrum of two to four halos). Every public name is available here, as
`bp.halos.<name>`.
"""

from boltzemu.jaxccl.halos.bocquet20 import MassFuncBocquet20
from boltzemu.jaxccl.halos.calculator import (
    HMCalculator,
)
from boltzemu.jaxccl.halos.concentration import (
    Concentration,
    ConcentrationBhattacharya13,
    ConcentrationConstant,
    ConcentrationDiemer15,
    ConcentrationDuffy08,
    ConcentrationIshiyama21,
    ConcentrationKlypin11,
    ConcentrationPrada12,
    convert_concentration,
    mass_translator,
)
from boltzemu.jaxccl.halos.hbias import (
    HaloBias,
    HaloBiasBhattacharya11,
    HaloBiasSheth01,
    HaloBiasSheth99,
    HaloBiasTinker10,
)
from boltzemu.jaxccl.halos.hmfunc import (
    MassFunc,
    MassFuncAngulo12,
    MassFuncBocquet16,
    MassFuncDespali16,
    MassFuncJenkins01,
    MassFuncPress74,
    MassFuncSheth99,
    MassFuncTinker08,
    MassFuncTinker10,
    MassFuncWatson13,
)
from boltzemu.jaxccl.halos.massdef import (  # noqa: F401
    HMIngredients,
    MassDef,
    MassDef200c,
    MassDef200m,
    MassDef500c,
    MassDefFof,
    MassDefVir,
    _mass_def,
    get_delta_c,
    lagrangian_radius,
    mass2radius_lagrangian,
    omega_m_of_a,
    rho_m,
    sigma_m,
)
from boltzemu.jaxccl.halos.nishimichi19 import MassFuncNishimichi19
from boltzemu.jaxccl.halos.pk import (
    HaloModelPk2D,
    halomod_bias_1pt,
    halomod_mean_profile_1pt,
    halomod_Pk2D,
    halomod_power_spectrum,
    halomod_ssc_response,
    halomod_Tk3D_1h,
    halomod_Tk3D_SSC,
    halomod_trispectrum_1h,
)
from boltzemu.jaxccl.halos.pk_4pt import (
    halomod_Tk3D_2h,
    halomod_Tk3D_3h,
    halomod_Tk3D_4h,
    halomod_Tk3D_cNG,
    halomod_Tk3D_SSC_linear_bias,
    halomod_trispectrum_2h_13,
    halomod_trispectrum_2h_22,
    halomod_trispectrum_3h,
    halomod_trispectrum_4h,
)
from boltzemu.jaxccl.halos.profiles import (
    HaloProfile,
    HaloProfileCIB,
    HaloProfileCIBShang12,
    HaloProfileEinasto,
    HaloProfileHernquist,
    HaloProfileHOD,
    HaloProfileMatter,
    HaloProfileNFW,
    HaloProfilePressure,
    HaloProfilePressureGNFW,
    Profile2pt,
    Profile2ptCIB,
    Profile2ptHOD,
    SatelliteShearHOD,
)

__all__ = [
    "halomod_Tk3D_2h",
    "halomod_Tk3D_3h",
    "halomod_Tk3D_4h",
    "halomod_Tk3D_cNG",
    "halomod_Tk3D_SSC_linear_bias",
    "halomod_trispectrum_2h_13",
    "halomod_trispectrum_2h_22",
    "halomod_trispectrum_3h",
    "halomod_trispectrum_4h",
    "ConcentrationBhattacharya13",
    "ConcentrationConstant",
    "ConcentrationDiemer15",
    "ConcentrationDuffy08",
    "ConcentrationIshiyama21",
    "ConcentrationKlypin11",
    "ConcentrationPrada12",
    "convert_concentration",
    "HaloBiasBhattacharya11",
    "HaloBiasSheth01",
    "HaloBiasSheth99",
    "HaloBiasTinker10",
    "halomod_Pk2D",
    "halomod_power_spectrum",
    "halomod_ssc_response",
    "halomod_Tk3D_1h",
    "halomod_Tk3D_SSC",
    "halomod_trispectrum_1h",
    "HaloModelPk2D",
    "HaloProfileEinasto",
    "HaloProfileHernquist",
    "HaloProfileHOD",
    "HaloProfileNFW",
    "HMCalculator",
    "lagrangian_radius",
    "mass_translator",
    "MassDef",
    "MassDef200c",
    "MassDef200m",
    "MassDef500c",
    "MassDefFof",
    "MassDefVir",
    "MassFuncAngulo12",
    "MassFuncBocquet16",
    "MassFuncBocquet20",
    "MassFuncNishimichi19",
    "MassFuncDespali16",
    "MassFuncJenkins01",
    "MassFuncPress74",
    "MassFuncSheth99",
    "MassFuncTinker08",
    "MassFuncTinker10",
    "MassFuncWatson13",
    "omega_m_of_a",
    "Profile2pt",
    "Profile2ptHOD",
    "rho_m",
    "sigma_m",
    "HaloProfilePressureGNFW",
    "HaloProfileCIBShang12",
    "Profile2ptCIB",
    "SatelliteShearHOD",
    "halomod_mean_profile_1pt",
    "halomod_bias_1pt",
    "HMIngredients",
    "MassFunc",
    "HaloBias",
    "Concentration",
    "HaloProfile",
    "HaloProfileMatter",
    "HaloProfilePressure",
    "HaloProfileCIB",
    "get_delta_c",
    "mass2radius_lagrangian",
]
