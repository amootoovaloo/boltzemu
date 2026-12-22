"""The cover's animation: a particle-mesh N-body simulation from boltzemu's linear power spectrum, rendered as a video.

Flat LCDM with boltzemu's fiducial parameters, 256^3 particles in a periodic box of 200 Mpc, forces on a 384^3 mesh
(cloud-in-cell, spectral Poisson solver and gradient), kick-drift-kick steps uniform in a from z = 49. The initial
conditions are Zel'dovich displacements of a Gaussian field with the emulated linear P(k), scaled by boltzemu's growth
factor. Units: Mpc, and time in 1/H0, so that

    dx/da = p / (a^3 E(a)),    dp/da = -grad(phi) / (a E(a)),    laplacian(phi) = (3/2) Omega_m delta / a.

A 50 Mpc slab is projected (slightly sheared, so that the starting lattice does not show) and drawn on a logarithmic
density scale in the cover's palette; the frames, uniform in ln a from z = 12, are encoded with ffmpeg:

    docs/assets/cover/simulation.mp4, simulation.webm, simulation.webp (the last frame, for reduced motion),
    simulation.json (frames per second and the redshift of each frame, for the page's label)

    uv run python scripts/make_cover_simulation.py        # about ten minutes
"""

import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import fft
from scipy.ndimage import gaussian_filter

import boltzemu as bp

OUT = Path(__file__).resolve().parents[1] / "docs" / "assets" / "cover"
BOX, PARTICLES, MESH = 200.0, 256, 384
A_START, STEPS = 1 / 50, 48
SLAB, TAPER = 50.0, 6.0                     # Mpc: the projected slab and the width of its soft edges
SHEAR = (0.091, 0.137)                      # the projection's shear: layers interleave instead of stacking
SIZE, FPS = 960, 30
FORM, HOLD, BLEND = 300, 60, 24             # frames: the web forms, holds, and blends back into the first frame
A_FIRST = 1 / 13                            # the first frame, z = 12
PAN = 0.18                                  # of the box, over the loop
SEED = 11
STOPS = [(0.00, "#05071c"), (0.28, "#0e1450"), (0.45, "#24308f"), (0.60, "#4c5dc4"), (0.72, "#8c9eff"),
         (0.82, "#dfe3fb"), (0.90, "#ffe0b0"), (0.96, "#ffc070"), (1.00, "#fff6e8")]
THREADS = -1


def palette():
    table = np.zeros((256, 3))
    stops = [(v, np.array([int(c[i:i + 2], 16) for i in (1, 3, 5)], float)) for v, c in STOPS]
    for i, v in enumerate(np.linspace(0, 1, 256)):
        j = max(k for k in range(len(stops) - 1) if stops[k][0] <= v)
        (v0, c0), (v1, c1) = stops[j], stops[min(j + 1, len(stops) - 1)]
        table[i] = c0 + (c1 - c0) * (0 if v1 == v0 else (v - v0) / (v1 - v0))
    return table.astype(np.uint8)


class Cosmology:
    def __init__(self):
        self.cosmo = bp.Cosmology(omega_cdm=0.12, omega_b=0.0224, h=0.67, n_s=0.965, sigma8=0.81,
                                  transfer_function="emulator")
        self.omega_m = float(self.cosmo.omega_m)
        self.d0 = float(self.cosmo.growth_factor_unnorm(1.0))

    def e(self, a):
        return float(np.asarray(bp.h_over_h0(self.cosmo, a)).ravel()[0])

    def growth(self, a):
        return float(self.cosmo.growth_factor_unnorm(a)) / self.d0

    def rate(self, a):
        return float(np.asarray(bp.growth_rate(self.cosmo, a)).ravel()[0])

    def power(self, k):
        table = np.geomspace(1e-4, 50, 3000)
        p = np.asarray(self.cosmo.linear_matter_power(table, 1.0))
        return np.exp(np.interp(np.log(np.where(k > 0, k, 1e-4)), np.log(table), np.log(p)))


def wavenumbers(n):
    k = 2 * np.pi * fft.fftfreq(n, d=BOX / n)
    kz = 2 * np.pi * fft.rfftfreq(n, d=BOX / n)
    return k[:, None, None], k[None, :, None], kz[None, None, :]


def initial_conditions(cosmology):
    """Zel'dovich at A_START: positions and momenta of PARTICLES^3 particles."""
    n = PARTICLES
    kx, ky, kz = wavenumbers(n)
    k2 = kx**2 + ky**2 + kz**2
    cell = BOX / n
    noise = np.random.default_rng(SEED).standard_normal((n, n, n))
    delta_k = fft.rfftn(noise, workers=THREADS) * np.sqrt(cosmology.power(np.sqrt(k2)) / cell**3)
    delta_k[0, 0, 0] = 0.0
    inverse = np.where(k2 > 0, 1 / np.where(k2 > 0, k2, 1), 0.0)
    psi = np.stack([fft.irfftn(1j * kk * inverse * delta_k, s=(n, n, n), workers=THREADS) for kk in (kx, ky, kz)],
                   axis=-1).reshape(-1, 3)                                            # at z = 0, Mpc
    q = (np.stack(np.meshgrid(*(np.arange(n),) * 3, indexing="ij"), axis=-1).reshape(-1, 3) + 0.5) * cell
    d, f, e = cosmology.growth(A_START), cosmology.rate(A_START), cosmology.e(A_START)
    x = (q + d * psi) % BOX
    p = A_START**2 * e * f * d * psi
    print(f"initial rms displacement {d * np.sqrt(np.mean(psi**2)) / cell:.2f} cells at z = {1 / A_START - 1:.0f}")
    return x, p


def cic_weights(x, n):
    """The eight cloud-in-cell neighbours of each position: flat indices (8, N) and weights (8, N)."""
    u = x / (BOX / n) - 0.5
    i0 = np.floor(u).astype(np.int64)
    t = u - i0
    indices, weights = [], []
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                i = ((i0[:, 0] + dx) % n) * n * n + ((i0[:, 1] + dy) % n) * n + (i0[:, 2] + dz) % n
                w = ((t[:, 0] if dx else 1 - t[:, 0]) * (t[:, 1] if dy else 1 - t[:, 1])
                     * (t[:, 2] if dz else 1 - t[:, 2]))
                indices.append(i)
                weights.append(w)
    return indices, weights


def accelerations(x, a, cosmology, kmesh):
    """-grad(phi) at the particles, from the density on the mesh."""
    n = MESH
    indices, weights = cic_weights(x, n)
    counts = np.zeros(n**3)
    for i, w in zip(indices, weights):
        counts += np.bincount(i, weights=w, minlength=n**3)
    delta = counts.reshape(n, n, n) / (len(x) / n**3) - 1
    kx, ky, kz, inverse = kmesh
    phi_k = -1.5 * cosmology.omega_m / a * fft.rfftn(delta, workers=THREADS) * inverse
    result = np.zeros_like(x)
    for axis, kk in enumerate((kx, ky, kz)):
        force = fft.irfftn(-1j * kk * phi_k, s=(n, n, n), workers=THREADS).ravel()
        result[:, axis] = sum(force[i] * w for i, w in zip(indices, weights))
    return result


def render(x, a, smoothing, pan, table):
    """The projected slab at one moment, on a logarithmic density scale, with adaptive smoothing (wide in the voids,
    narrow in the halos, as simulation renderers do) and a soft bloom around the densest structures."""
    z = x[:, 2]
    weight = np.clip(np.minimum(z, SLAB - z) / TAPER + 0.5, 0, 1) * (z < SLAB + TAPER)
    keep = weight > 0
    px = (x[keep, 0] + SHEAR[0] * z[keep] + pan * BOX) % BOX
    py = (x[keep, 1] + SHEAR[1] * z[keep]) % BOX
    grid, _, _ = np.histogram2d(py, px, bins=SIZE, range=((0, BOX), (0, BOX)), weights=weight[keep])
    mean = (PARTICLES**3 * SLAB / BOX) / SIZE**2
    spacing = SIZE / PARTICLES
    narrow = gaussian_filter(grid, smoothing, mode="wrap")
    wide = gaussian_filter(grid, max(smoothing, 0.9 * spacing), mode="wrap")
    local = np.log10(np.maximum(gaussian_filter(grid, 2.5 * spacing, mode="wrap") / mean, 1e-3))
    sharp = np.clip((local - 0.1) / 0.6, 0, 1)                            # 0 in the voids, 1 in the halos
    density = (1 - sharp) * wide + sharp * narrow
    level = np.log10(np.maximum(density / mean, 1e-3))
    value = np.clip((level - np.log10(0.25)) / (np.log10(40.0) - np.log10(0.25)), 0, 1)
    bright = np.clip((value - 0.7) / 0.3, 0, 1)
    value = np.clip(value + 0.35 * gaussian_filter(bright, 2.2 * spacing, mode="wrap"), 0, 1)   # bloom
    return table[(value * 255).astype(np.uint8)][::-1]


def main():
    started = time.perf_counter()
    cosmology, table = Cosmology(), palette()
    kx, ky, kz = wavenumbers(MESH)
    k2 = kx**2 + ky**2 + kz**2
    kmesh = (kx, ky, kz, np.where(k2 > 0, 1 / np.where(k2 > 0, k2, 1), 0.0))
    x, p = initial_conditions(cosmology)
    steps = np.linspace(A_START, 1.0, STEPS + 1)
    frame_a = np.exp(np.linspace(np.log(A_FIRST), 0.0, FORM))
    spacing = SIZE / PARTICLES                                            # pixels between particles, at the start
    frames = Path(tempfile.mkdtemp(prefix="boltzemu_cover_"))
    redshifts, written = [], 0
    force = accelerations(x, steps[0], cosmology, kmesh)
    for i in range(STEPS):
        a0, a1 = steps[i], steps[i + 1]
        am = 0.5 * (a0 + a1)
        previous = x.copy()
        p += force * (am - a0) / (am * cosmology.e(am))                   # kick, half a step
        x = (x + p * (a1 - a0) / (am**3 * cosmology.e(am))) % BOX         # drift
        force = accelerations(x, a1, cosmology, kmesh)
        p += force * (a1 - am) / (am * cosmology.e(am))                   # kick, half a step
        moved = x - previous
        moved -= BOX * np.round(moved / BOX)
        for a in frame_a[(frame_a > a0) & (frame_a <= a1) | ((i == 0) & (frame_a <= a0))]:
            t = np.clip((a - a0) / (a1 - a0), 0, 1)
            growth = cosmology.growth(a)
            smoothing = max(1.0, spacing * 0.55 * (1 - min(growth / 0.45, 1)) + 1.0)
            pan = PAN * written / (FORM + HOLD)
            image = render((previous + t * moved) % BOX, a, smoothing, pan, table)
            Image.fromarray(image).save(frames / f"{written:04d}.png")
            redshifts.append(round(1 / a - 1, 3))
            written += 1
        print(f"step {i + 1}/{STEPS}: z = {1 / a1 - 1:.2f}, {written} frames, {time.perf_counter() - started:.0f} s")
    last = np.asarray(Image.open(frames / f"{written - 1:04d}.png"))
    for j in range(HOLD):                                                 # the web at z = 0, still panning
        pan = PAN * (FORM + j) / (FORM + HOLD)
        image = render(x, 1.0, 1.0, pan, table)
        Image.fromarray(image).save(frames / f"{written:04d}.png")
        redshifts.append(0.0)
        written += 1
    first = np.asarray(Image.open(frames / "0000.png")).astype(float)
    tail = np.asarray(Image.open(frames / f"{written - 1:04d}.png")).astype(float)
    for j in range(BLEND):                                                # back into the first frame
        t = (j + 1) / (BLEND + 1)
        Image.fromarray(((1 - t) * tail + t * first).astype(np.uint8)).save(frames / f"{written:04d}.png")
        redshifts.append(redshifts[0] if t > 0.5 else 0.0)
        written += 1
    OUT.mkdir(parents=True, exist_ok=True)
    Image.fromarray(last).save(OUT / "simulation.webp", quality=85)
    common = ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", str(frames / "%04d.png")]
    subprocess.run(common + ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "24", "-preset", "slow",
                             "-movflags", "+faststart", str(OUT / "simulation.mp4")], check=True)
    subprocess.run(common + ["-c:v", "libvpx-vp9", "-b:v", "0", "-crf", "36", "-row-mt", "1",
                             str(OUT / "simulation.webm")], check=True)
    (OUT / "simulation.json").write_text(json.dumps({"fps": FPS, "z": redshifts}, separators=(",", ":")))
    shutil.rmtree(frames)
    sizes = ", ".join(f"{f.name} {f.stat().st_size / 1e6:.1f} MB" for f in sorted(OUT.glob("simulation.*")))
    print(f"{written} frames in {time.perf_counter() - started:.0f} s; {sizes}")


if __name__ == "__main__":
    main()
