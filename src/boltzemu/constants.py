"""All fixed numbers of boltzemu, in one place. Units: Mpc, km/s, K."""

import math

# physical constants and conventions
C_KM_S = 299792.458          # speed of light, km/s
T_CMB = 2.7255               # CMB temperature today, K
N_EFF = 3.044                # effective number of (massless) neutrino species
K_PIVOT = 0.05               # pivot scale of the primordial spectrum, 1/Mpc
HUBBLE_TIME_GYR = 3.0856775814913673e19 / 100 / 3.15576e16   # 1 / (100 km/s/Mpc) in Gyr (Julian years)
NEUTRINO_RATIO = 7 / 8 * (4 / 11) ** (4 / 3)   # rho_nu / rho_gamma per massless species
# neutrino mass splittings (eV^2), CCL's: Delta m^2_21, and Delta m^2_31 for the normal and inverted hierarchies
DELTA_M21_SQ, DELTA_M31_SQ_NORMAL, DELTA_M31_SQ_INVERTED = 7.62e-5, 2.55e-3, -2.43e-3
NEUTRINO_EV_PER_OMEGA_H2 = 93.14              # sum of masses (eV) per Omega_nu h^2, CCL's conversion
SIGMA_T_OVER_ME_C2 = 4.01710079e-06           # sigma_T / (m_e c^2) in Mpc cm^3 / eV: the tSZ kernel (CCL's value)

# photon density omega_gamma = Omega_gamma h^2 from T_CMB: rho_gamma = (pi^2 / 15) (k_B T)^4 / (hbar c)^3,
# rho_crit / h^2 = 3 (100 km/s/Mpc)^2 c^2 / (8 pi G); CODATA 2018 constants (SI)
_K_B, _HBAR, _C, _G, _MPC = 1.380649e-23, 1.054571817e-34, 2.99792458e8, 6.67430e-11, 3.0856775814913673e22
OMEGA_GAMMA_H2 = ((3.141592653589793**2 / 15) * (_K_B * T_CMB) ** 4 / (_HBAR * _C) ** 3
                  / (3 * (1e5 / _MPC) ** 2 * _C**2 / (8 * 3.141592653589793 * _G)))

# sigma8 integral, equation (5) of plan.md: log-spaced k grid, 1/Mpc
SIGMA8_K_MIN = 1e-5
SIGMA8_K_MAX = 50.0
SIGMA8_N_K = 4000
SIGMA8_R = 8.0               # top-hat radius, Mpc/h

# growth factor without radiation, equation (4): Gauss-Legendre quadrature nodes (used to test the ODE solver)
GROWTH_QUADRATURE_NODES = 64

# growth factor with radiation: reference solution of equation (3), RK4 in ln a
GROWTH_ODE_A_INITIAL = 1e-6          # start, deep in radiation domination (Meszaros growing mode)
GROWTH_ODE_STEPS = 4000              # fixed RK4 steps from GROWTH_ODE_A_INITIAL to a = 1

# CLASS reference runs
CLASS_K_MAX = 60.0           # largest k computed, 1/Mpc (beyond SIGMA8_K_MAX)
CLASS_Z_MAX = 10.0           # largest redshift computed
CLASS_A_S = 2.1e-9           # fixed amplitude: Cosmology sets its own normalisation
CLASS_K_NORM = 1e-5          # k where the CLASS transfer function is normalised to 1, 1/Mpc

# growth network N1(a, Omega_m, h), work plan step 2
GROWTH_A_INITIAL = 1e-3              # start of the domain, deep in matter domination
GROWTH_X_INITIAL = math.log(GROWTH_A_INITIAL)   # the same, as x = ln a
# (network size and training: config.GrowthConfig)

# emulators of CLASS's transfer function, work plan steps 4 and 7 (grids, sizes and training: config.py)
EMULATOR_N_MASSIVE_NU = 3            # degenerate massive neutrino species in the "nu" and "nu_w" emulators

# massive neutrinos (background): Fermi-Dirac energy density by Gauss-Laguerre quadrature
BOLTZMANN_EV = 8.617333262e-5        # k_B in eV / K
NEUTRINO_QUADRATURE_NODES = 80
# k_B T_nu today, for every neutrino species: (4/11)^(1/3) (N_EFF/3)^(1/4) T_CMB (see background.py)
NEUTRINO_TEMPERATURE_RATIO = (4 / 11) ** (1 / 3) * (N_EFF / 3) ** 0.25   # T_nu / T_CMB (CLASS's T_ncdm)
NEUTRINO_TEMPERATURE_EV = BOLTZMANN_EV * T_CMB * NEUTRINO_TEMPERATURE_RATIO

# the CCL port (jaxccl/: distances.py, cells.py, correlations.py) and halofit (backends/nonlinear/halofit.py)
DISTANCE_A_MIN = 1e-9                # the distance and age integrals start here (radiation domination)
DISTANCE_N_A = 4096                  # log-spaced scale factors of the tables
HALOFIT_K_MIN, HALOFIT_K_MAX = 1e-5, 1e3   # 1/Mpc: the sigma(R) integrals of halofit
HALOFIT_N_K = 1600                   # log-spaced k (200 per decade)
HALOFIT_SIGMA_PRECISION = 0.05       # smallest R: exp(-(k_max R)^2) = this (as in CLASS)
HALOFIT_MIN_K_NONLINEAR = 1e-4       # 1/Mpc: below, P_NL = P_lin; sets the largest R of the bisection
HALOFIT_BISECTION_STEPS = 60         # bisection in ln R for sigma(R) = 1, then one Newton step
# critical density today for h = 1, M_sun / Mpc^3: 3 (100 km/s/Mpc)^2 / (8 pi G) (CCL's constants)
SOLAR_MASS_KG = 1.988409871e30
SIGMA_CRIT_PREFACTOR = _C**2 / (4 * 3.141592653589793 * _G) * _MPC / SOLAR_MASS_KG   # c^2 / 4 pi G, M_sun/Mpc
RHO_CRITICAL_H2 = 3 * (1e5 / _MPC) ** 2 / (8 * 3.141592653589793 * _G) * _MPC**3 / SOLAR_MASS_KG
DELTA_C_EDS = 1.68647019984          # linear collapse threshold, Einstein-de Sitter: (3/20) (12 pi)^(2/3)
HALO_LOG10_M_MIN, HALO_LOG10_M_MAX, HALO_N_M = 8.0, 16.0, 128      # mass grid of the halo-model integrals
H_GHZ_OVER_K_B = 0.0479924466          # h (1 GHz) / k_B in K: the CIB's dust spectrum
CIB_GAUSS_NODES = 96                  # Gauss-Legendre nodes of the CIB's subhalo-luminosity integral
SATELLITE_SHEAR_GAUSS_NODES = 512     # radial nodes of the satellite-shear transform (k R up to several hundred)
SATELLITE_SHEAR_X_MAX, SATELLITE_SHEAR_N_X = 2000.0, 100001      # its angular kernel, tabulated in x = k r
PROJECTION_GAUSS_NODES = 128          # Gauss-Legendre nodes of the projected halo profiles
PROJECTION_REACH = 1e4                # ... of untruncated halos: integrated out to this many halo radii
COUNTS_A_MIN = 0.1                    # number counts start here by default (z = 9), as CCL
# trispectrum of 2, 3 and 4 halos: angles between k1 and -k2, nodes in ln(angle) below the split and linear above
TRISPECTRUM_ANGLE_MIN, TRISPECTRUM_ANGLE_SPLIT = 1e-6, 0.3
TRISPECTRUM_N_SMALL, TRISPECTRUM_N_LARGE, TRISPECTRUM_N_K = 96, 48, 2000
TRISPECTRUM_SQUEEZED = 3.0         # ratio of wavenumbers above which the trispectrum's cancellations are analytic
EINASTO_GAUSS_NODES = 512            # Gauss-Legendre nodes of the truncated Einasto transform
EINASTO_Q_MIN, EINASTO_Q_MAX, EINASTO_N_Q = 1e-4, 1e6, 4000   # k r_s of the untruncated transform's table
IA_C1_RHO_CRIT = 5e-14 * 2.7753662724e11      # C1 rho_crit of intrinsic alignments, C1 = 5e-14 Mpc^3 / (h^2 M_sun)
CELL_N_Z = 600                       # redshifts of the Limber integral (uniform from CELL_Z_MIN)
CELL_Z_MIN = 1e-3
# a kernel that does not vanish at z = 0 (tSZ, CIB) needs log-spaced redshifts up to CELL_Z_LOW
CELL_Z_MIN_LOW, CELL_Z_LOW, CELL_N_Z_LOW = 1e-4, 0.2, 300
CELL_N_Z_HIGH = 300                  # extra redshifts, uniform in ln(1 + z), up to a CMB source (z ~ 1100)
CELL_Z_POWER = 10.0                  # above it P(k, z) = P(k, CELL_Z_POWER) [D(z) / D(CELL_Z_POWER)]^2
CELL_K_MIN, CELL_K_MAX, CELL_N_K = 1e-5, 1e3, 800   # 1/Mpc: the P(k, z) table of the Limber integral

# numerical grids of the observables (independent of cosmology)
# one-loop perturbation theory (jaxccl.nl_pt): range (1/Mpc) and points of the linear spectrum, nodes in q / k and angle
NLPT_K_MIN, NLPT_K_MAX, NLPT_N_K = 1e-5, 1e3, 2000
NLPT_NODES_PER_OCTAVE, NLPT_N_MU = 22, 64
NLPT_A_MIN, NLPT_N_A = 1 / 11, 48                                            # scale factors of its spectra
# angular spectra without Limber (jaxccl.nonlimber): FFTLog over ln(chi), chi in Mpc, its bias and the k kept
NONLIMBER_CHI_MIN, NONLIMBER_CHI_MAX, NONLIMBER_N_CHI, NONLIMBER_BIAS = 0.3, 2e4, 2048, 1.01
NONLIMBER_K_MIN, NONLIMBER_K_MAX = 1e-5, 1e3                                 # 1/Mpc
NONLIMBER_GROWTH_K_MIN, NONLIMBER_GROWTH_K_MAX, NONLIMBER_N_GROWTH = 3e-5, 3.0, 16    # k of the linear growth
FFTLOG_K_MIN, FFTLOG_K_MAX, FFTLOG_N = 1e-5, 1e4, 2048   # 1/Mpc: the k grid of xi(r) and its multipoles
FFTLOG_BIAS = 1.5                                         # q: k^3 P k^-q decays at both ends of the grid
DISC_X_MIN, DISC_X_MAX, DISC_N_X = 1e-4, 1e4, 4000        # x = k R of the disc window of sigma_B^2
TK3D_A_MIN, TK3D_N_A = 0.1, 64                            # default trispectrum tables: a in [0.1, 1] (z <= 9)
TK3D_K_MIN, TK3D_K_MAX, TK3D_N_K = 1e-4, 1e2, 160         # ... and k in 1/Mpc, log-spaced
Z_CMB_SOURCE = 1100.0                                     # default source plane of CMB lensing
ISW_Z_MAX = 6.0                                           # default largest redshift of the ISW kernel

# memory bounds of the training-data generation (data.py)
CLASS_RUNS_PER_CHUNK = 1024                               # CLASS runs between two growth integrations
BASELINE_BATCH = 256                                      # cosmologies per vmapped growth integration
