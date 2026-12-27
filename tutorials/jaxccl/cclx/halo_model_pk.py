# ruff: noqa
# CCLX's Halo-model-Pk.ipynb (https://github.com/LSSTDESC/CCLX, commit 738bee0): its code cells,
# joined, with the plotting lines removed. Otherwise unchanged.
# Copyright (c) 2016-2018, the LSSTDESC CCL contributors. BSD 3-clause licence: see LICENSE.

import numpy as np
import pyccl as ccl
from scipy.special import erf

# Cosmology
cosmo = ccl.Cosmology(Omega_c=0.27, Omega_b=0.045, h=0.67, sigma8=0.83, n_s=0.96)

# Wavenumbers and scale factors
k_arr = np.geomspace(1E-4,1E1,256)
a_arr = np.linspace(0.1,1,32)

# We will use a mass definition with Delta = 200 times the matter density
hmd_200m = ccl.halos.MassDef200m

# The Duffy 2008 concentration-mass relation
cM = ccl.halos.ConcentrationDuffy08(mass_def=hmd_200m)

# The Tinker 2008 mass function
nM = ccl.halos.MassFuncTinker08(mass_def=hmd_200m)

# The Tinker 2010 halo bias
bM = ccl.halos.HaloBiasTinker10(mass_def=hmd_200m)

# The NFW profile to characterize the matter density around halos
pM = ccl.halos.HaloProfileNFW(mass_def=hmd_200m, concentration=cM, fourier_analytic=True)

pg = ccl.halos.HaloProfileHOD(mass_def=hmd_200m, concentration=cM)

hmc = ccl.halos.HMCalculator(mass_function=nM, halo_bias=bM, mass_def=hmd_200m)

pk_MM = ccl.halos.halomod_power_spectrum(cosmo, hmc, k_arr, 1., pM)

pk_gM = ccl.halos.halomod_power_spectrum(cosmo, hmc, k_arr, 1., pg, prof2=pM)

HOD2pt = ccl.halos.Profile2ptHOD()
    
pk_gg = ccl.halos.halomod_power_spectrum(cosmo, hmc, k_arr, 1.,
                                         pg, prof_2pt=HOD2pt)


z_arr = np.linspace(0,0.5,256)
nz_arr = np.exp(-((z_arr - 0.25) / 0.05)**2)

# We give it unit bias because the HOD P(k) is already biased
t_g = ccl.NumberCountsTracer(cosmo, dndz=(z_arr, nz_arr), bias=(z_arr, np.ones_like(z_arr)), has_rsd=False)
t_M = ccl.WeakLensingTracer(cosmo, dndz=(z_arr, nz_arr))

pk_MMf = ccl.halos.halomod_Pk2D(cosmo, hmc, pM,
                                lk_arr=np.log(k_arr), a_arr=a_arr)
pk_gMf = ccl.halos.halomod_Pk2D(cosmo, hmc, pg, prof2=pM,
                                lk_arr=np.log(k_arr), a_arr=a_arr)
pk_ggf = ccl.halos.halomod_Pk2D(cosmo, hmc, pg, prof_2pt=HOD2pt,
                                lk_arr=np.log(k_arr), a_arr=a_arr)

l_arr = np.unique(np.geomspace(2, 1000, 64).astype(int))

cl_MM = ccl.angular_cl(cosmo, t_M, t_M, l_arr, p_of_k_a=pk_MMf)
cl_gM = ccl.angular_cl(cosmo, t_g, t_M, l_arr, p_of_k_a=pk_gMf)
cl_gg = ccl.angular_cl(cosmo, t_g, t_g, l_arr, p_of_k_a=pk_ggf)

lfac = l_arr * (l_arr + 1) / (2 * np.pi)
