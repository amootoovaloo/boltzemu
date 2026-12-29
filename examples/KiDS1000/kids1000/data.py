"""The measurements: band powers, covariance and redshift distributions from the FITS file, with the scale cuts."""

from typing import NamedTuple

import numpy as np
from astropy.io import fits

from kids1000.config import N_REDSHIFT_BINS, DataConfig, ScaleCuts


class BandPowerData(NamedTuple):
    """The data after the scale cuts, and the redshift distributions.

    Attributes:
        values: The band powers, (n_data,).
        covariance: Their covariance, (n_data, n_data).
        bin_1: First redshift bin of each band power, from 0, (n_data,).
        bin_2: Second redshift bin, from 0, (n_data,).
        band: Band of multipoles, from 0, (n_data,).
        ell: Centre of that band, (n_data,).
        z: Redshifts of the distributions, starting with z = 0, (n_z,).
        nz: Redshift distributions, zero at z = 0, (n_bins, n_z).
        shift_covariance: Covariance of the shifts of the distributions, (n_bins, n_bins).
    """

    values: np.ndarray
    covariance: np.ndarray
    bin_1: np.ndarray
    bin_2: np.ndarray
    band: np.ndarray
    ell: np.ndarray
    z: np.ndarray
    nz: np.ndarray
    shift_covariance: np.ndarray


def _native(array: np.ndarray, dtype: type = float) -> np.ndarray:
    """A copy in the machine's byte order (FITS is big-endian, which JAX refuses)."""
    return np.array(array, dtype=dtype)


def _covariance_block(hdu: fits.ImageHDU, name: str, size: int) -> np.ndarray:
    """The block of one statistic, found from the header (`NAME_i`, `STRT_i`)."""
    starts = {hdu.header[f"NAME_{i}"]: hdu.header[f"STRT_{i}"] for i in range(len(hdu.header["NAME_*"]))}
    if name not in starts:
        raise KeyError(f"the covariance holds {sorted(starts)}, not {name!r}")
    block = slice(starts[name], starts[name] + size)
    return _native(hdu.data[block, block])


def kept(ell: np.ndarray, bin_1: np.ndarray, bin_2: np.ndarray, cuts: ScaleCuts) -> np.ndarray:
    """The band powers the scale cuts keep: a mask. Redshift bins are counted from 1, in either order."""
    low, high = cuts.ell_range
    mask = (ell >= low) & (ell <= high)
    for first, second in cuts.cut_pairs:
        mask &= ~(((bin_1 == first) & (bin_2 == second)) | ((bin_1 == second) & (bin_2 == first)))
    return mask


def load_data(config: DataConfig, cuts: ScaleCuts) -> BandPowerData:
    """Read the FITS file and the covariance of the shifts, and apply the scale cuts."""
    with fits.open(config.file) as tables:
        table = tables[config.data_extension].data
        values, ell = _native(table["VALUE"]), _native(table["ANG"])
        bin_1, bin_2, band = (_native(table[name], int) for name in ("BIN1", "BIN2", "ANGBIN"))
        covariance = _covariance_block(tables[config.covariance_extension], config.data_extension, len(values))
        redshifts = tables[config.redshift_extension].data
        z = np.concatenate([[0.0], _native(redshifts["Z_MID"])])
        nz = np.stack([np.concatenate([[0.0], _native(redshifts[f"BIN{i + 1}"])]) for i in range(N_REDSHIFT_BINS)])
    mask = kept(ell, bin_1, bin_2, cuts)
    if not mask.any():
        raise ValueError("the scale cuts leave no data")
    return BandPowerData(
        values=values[mask],
        covariance=covariance[np.ix_(mask, mask)],
        bin_1=bin_1[mask] - 1,
        bin_2=bin_2[mask] - 1,
        band=band[mask] - 1,
        ell=ell[mask],
        z=z,
        nz=nz,
        shift_covariance=np.loadtxt(config.shift_covariance_file),
    )
