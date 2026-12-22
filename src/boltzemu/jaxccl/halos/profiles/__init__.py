r"""Halo profiles in Fourier space, and the one-halo two-point profiles. See the `halos` package docstring.

The profiles are NFW, Hernquist, Einasto, the HOD of galaxies, the GNFW electron pressure, the CIB emissivity and
the intrinsic shear of satellites; `HaloProfile`, `HaloProfileMatter`, `HaloProfilePressure` and `HaloProfileCIB`
are the bases of a profile of one's own. The two-point profiles are `Profile2pt`, `Profile2ptHOD` and `Profile2ptCIB`.
"""

from boltzemu.jaxccl.halos.profiles.base import HaloProfile, HaloProfileCIB, HaloProfileMatter, HaloProfilePressure
from boltzemu.jaxccl.halos.profiles.cib import HaloProfileCIBShang12
from boltzemu.jaxccl.halos.profiles.hod import HaloProfileHOD, SatelliteShearHOD
from boltzemu.jaxccl.halos.profiles.matter import HaloProfileEinasto, HaloProfileHernquist, HaloProfileNFW
from boltzemu.jaxccl.halos.profiles.pressure import HaloProfilePressureGNFW
from boltzemu.jaxccl.halos.profiles.two_point import Profile2pt, Profile2ptCIB, Profile2ptHOD

__all__ = [
    "HaloProfile",
    "HaloProfileCIB",
    "HaloProfileMatter",
    "HaloProfilePressure",
    "HaloProfileCIBShang12",
    "HaloProfileEinasto",
    "HaloProfileHOD",
    "HaloProfileHernquist",
    "HaloProfileNFW",
    "HaloProfilePressureGNFW",
    "Profile2pt",
    "Profile2ptCIB",
    "Profile2ptHOD",
    "SatelliteShearHOD",
]
