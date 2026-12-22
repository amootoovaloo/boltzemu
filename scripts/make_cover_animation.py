"""The data of the cover's animation: the cosmic web forming in the Zel'dovich approximation, from boltzemu's own
linear power spectrum and growth factor.

A Gaussian random field with the emulated linear P(k) at z = 0 is drawn on a periodic grid; its displacement field,
psi_k = i k delta_k / k^2 (lightly smoothed), moves particles from a thin slab of the grid. The page moves each
particle by D(z) / D(0) times its displacement, so only the displacements at z = 0 and a table of D(z) are written:

    docs/assets/cover/web.bin     int16 displacements (x, y) of every particle, in units of 1/64 of a cell
    docs/assets/cover/web.json    grid shape, D(z) / D(0), and P(k) at z = 0 for the curve along the bottom

    uv run python scripts/make_cover_animation.py
"""

import json
from pathlib import Path

import numpy as np

import boltzemu as bp

OUT = Path(__file__).resolve().parents[1] / "docs" / "assets" / "cover"
NX, NY, NZ = 320, 160, 64            # cells; the slab is the first LAYERS planes in z
LAYERS = 2
CELL = 2.0                           # Mpc
SMOOTHING = 1.6                      # cells: a Gaussian filter, so that shells do not cross too much at z = 0
QUANTUM = 64                         # the displacements are stored in units of 1/QUANTUM of a cell
SEED = 7


def main():
    cosmo = bp.Cosmology(omega_cdm=0.12, omega_b=0.0224, h=0.67, n_s=0.965, sigma8=0.81, transfer="emulator")
    kx = 2 * np.pi * np.fft.fftfreq(NX, d=CELL)
    ky = 2 * np.pi * np.fft.fftfreq(NY, d=CELL)
    kz = 2 * np.pi * np.fft.rfftfreq(NZ, d=CELL)
    k = np.sqrt(kx[:, None, None] ** 2 + ky[None, :, None] ** 2 + kz[None, None, :] ** 2)
    k_table = np.geomspace(1e-4, 10, 2000)
    p_table = np.asarray(cosmo.linear_power(k_table, 0.0))[0]
    power = np.interp(np.log(np.where(k > 0, k, 1e-4)), np.log(k_table), p_table)

    noise = np.random.default_rng(SEED).standard_normal((NX, NY, NZ))
    delta_k = np.fft.rfftn(noise) * np.sqrt(power / CELL**3)            # <|delta|^2> as the continuous P(k)
    delta_k *= np.exp(-0.5 * (k * SMOOTHING * CELL) ** 2)
    delta_k[0, 0, 0] = 0.0
    inverse_k2 = np.where(k > 0, 1 / np.where(k > 0, k, 1) ** 2, 0.0)
    psi = [np.fft.irfftn(1j * kk * inverse_k2 * delta_k, s=(NX, NY, NZ), axes=(0, 1, 2))[:, :, :LAYERS] / CELL
           for kk in (kx[:, None, None], ky[None, :, None])]           # in cells

    stored = np.stack([np.clip(np.round(p * QUANTUM), -32767, 32767) for p in psi], axis=-1).astype("<i2")
    order = np.transpose(stored, (2, 1, 0, 3))                          # layer, y, x, component
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "web.bin").write_bytes(order.tobytes())

    z = np.concatenate([np.linspace(0, 3, 61), np.geomspace(3.2, 30, 40)])
    growth = np.asarray(cosmo.growth_factor(z))
    k_curve = np.geomspace(1e-3, 1.0, 240)
    meta = dict(nx=NX, ny=NY, layers=LAYERS, quantum=QUANTUM, cell_mpc=CELL,
                z=np.round(z, 4).tolist(), growth=np.round(growth / growth[0], 6).tolist(),
                k=np.round(k_curve, 6).tolist(),
                pk=np.round(np.asarray(cosmo.linear_power(k_curve, 0.0))[0], 3).tolist())
    (OUT / "web.json").write_text(json.dumps(meta, separators=(",", ":")))
    rms = np.sqrt(np.mean(np.concatenate([p.ravel() for p in psi]) ** 2))
    print(f"{NX * NY * LAYERS} particles; rms displacement at z = 0: {rms:.2f} cells ({rms * CELL:.1f} Mpc); "
          f"{(OUT / 'web.bin').stat().st_size / 1024:.0f} kB + {(OUT / 'web.json').stat().st_size / 1024:.0f} kB")


if __name__ == "__main__":
    main()
