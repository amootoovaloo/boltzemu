// The cover: the cosmic web forming, in the Zel'dovich approximation, from boltzemu's own linear power spectrum
// and growth factor (scripts/make_cover_animation.py writes the displacements and D(z)). Each particle sits at
// q + D(z)/D(0) psi(q); the page counts them per pixel and colours the density. With reduced motion, z = 0, still.
(function () {
  const STOPS = [[0.00, [57, 73, 171, 0]], [0.18, [57, 73, 171, 0.55]], [0.40, [140, 158, 255, 0.85]],
                 [0.65, [197, 202, 233, 0.95]], [0.85, [255, 255, 255, 1]], [1.00, [255, 209, 128, 1]]];
  const FORM = 14, HOLD = 4, FADE = 1.5;                    // seconds: the web forms, stays, fades
  const A_START = 1 / 26;                                   // z = 25
  const PIXELS_PER_CELL = 1.6;

  function colourTable() {
    const table = new Uint8ClampedArray(256 * 4);
    for (let i = 0; i < 256; i++) {
      const v = i / 255;
      let j = 0;
      while (j < STOPS.length - 2 && v > STOPS[j + 1][0]) j++;
      const [v0, c0] = STOPS[j], [v1, c1] = STOPS[j + 1], t = (v - v0) / (v1 - v0);
      for (let c = 0; c < 3; c++) table[4 * i + c] = c0[c] + t * (c1[c] - c0[c]);
      table[4 * i + 3] = 255 * (c0[3] + t * (c1[3] - c0[3]));
    }
    return table;
  }

  function interp(x, xs, ys) {
    if (x <= xs[0]) return ys[0];
    for (let i = 1; i < xs.length; i++) {
      if (x <= xs[i]) return ys[i - 1] + (x - xs[i - 1]) * (ys[i] - ys[i - 1]) / (xs[i] - xs[i - 1]);
    }
    return ys[ys.length - 1];
  }

  async function start() {
    const canvas = document.getElementById("bz-hero-animation");
    if (!canvas || canvas.dataset.started) return;
    canvas.dataset.started = "1";
    const script = document.querySelector('script[src*="javascripts/hero.js"]');
    const base = new URL("../assets/cover/", script ? script.src : document.baseURI);
    let meta, psi;
    try {
      const [m, b] = await Promise.all([fetch(new URL("web.json", base)), fetch(new URL("web.bin", base))]);
      meta = await m.json();
      psi = new Int16Array(await b.arrayBuffer());
    } catch (error) {
      console.warn("boltzemu cover: no animation data", error);
      return;
    }
    const { nx, ny, layers, quantum } = meta;
    const count = nx * ny * layers;
    // a fixed offset inside each cell, so that the starting lattice does not show (a glass rather than a grid)
    const jitter = new Float32Array(2 * count);
    let seed = 12345;
    for (let i = 0; i < jitter.length; i++) {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      jitter[i] = seed / 4294967296 - 0.5;
    }

    const context = canvas.getContext("2d");
    const still = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const colours = colourTable();
    const label = document.getElementById("bz-hero-redshift");
    const inset = document.getElementById("bz-hero-spectrum");
    const insetContext = inset ? inset.getContext("2d") : null;
    let width = 0, height = 0, scale = 1, density, image;
    const pointer = { x: 0, y: 0 }, eased = { x: 0, y: 0 };

    function resize() {
      // about PIXELS_PER_CELL pixels per grid cell, stretched smoothly by the browser: a glowing field, not dots
      const cssScale = Math.max(canvas.clientWidth / nx, canvas.clientHeight / ny);
      const ratio = PIXELS_PER_CELL / cssScale;
      width = Math.max(1, Math.round(canvas.clientWidth * ratio));
      height = Math.max(1, Math.round(canvas.clientHeight * ratio));
      canvas.width = width;
      canvas.height = height;
      scale = Math.max(width / nx, height / ny);                         // pixels per cell, covering the canvas
      density = new Float32Array(width * height);
      image = context.createImageData(width, height);
      if (inset) {
        inset.width = inset.clientWidth * (window.devicePixelRatio || 1);
        inset.height = inset.clientHeight * (window.devicePixelRatio || 1);
      }
    }

    function drawField(growth, fade) {
      density.fill(0);
      const shiftX = eased.x * 6, shiftY = eased.y * 3;                 // cells
      for (let i = 0, j = 0; i < count; i++, j += 2) {
        const cell = i % (nx * ny);
        const qx = cell % nx, qy = (cell / nx) | 0;
        let x = qx + jitter[j] + growth * psi[j] / quantum + shiftX;
        let y = qy + jitter[j + 1] + growth * psi[j + 1] / quantum + shiftY;
        x = ((x % nx) + nx) % nx;
        y = ((y % ny) + ny) % ny;
        const px = (x * scale) | 0, py = height - 1 - ((y * scale) | 0);
        if (px < width && py >= 0) density[py * width + px] += 1;
      }
      const mean = layers / (scale * scale);                            // particles per pixel on average
      const top = Math.log1p(4 * 9), data = image.data;
      for (let p = 0; p < density.length; p++) {
        const v = Math.min(255, (255 * Math.log1p(4 * density[p] / mean) / top) | 0);
        const o = 4 * p, c = 4 * v;
        data[o] = colours[c];
        data[o + 1] = colours[c + 1];
        data[o + 2] = colours[c + 2];
        data[o + 3] = colours[c + 3] * fade;
      }
      context.putImageData(image, 0, 0);
    }

    function drawSpectrum(growth, fade) {
      if (!insetContext) return;
      const w = inset.width, h = inset.height, pad = 0.08 * h;
      const lk = meta.k.map(Math.log10), lp0 = meta.pk.map(Math.log10);
      const lkMin = lk[0], lkMax = lk[lk.length - 1];
      const lpMax = Math.max(...lp0), lpMin = lpMax - 5;               // five decades, z = 0 at the top
      const shift = 2 * Math.log10(Math.max(growth, 1e-3));
      insetContext.clearRect(0, 0, w, h);
      insetContext.globalAlpha = 0.85 * fade;
      const line = insetContext.createLinearGradient(0, 0, w, 0);
      line.addColorStop(0, "#ffffff");
      line.addColorStop(0.55, "#8c9eff");
      line.addColorStop(1, "#ffd180");
      insetContext.strokeStyle = line;
      insetContext.lineWidth = Math.max(1.5, h / 40);
      insetContext.shadowColor = "rgba(140, 158, 255, 0.8)";
      insetContext.shadowBlur = h / 12;
      insetContext.beginPath();
      lk.forEach((x, i) => {
        const px = pad + (x - lkMin) / (lkMax - lkMin) * (w - 2 * pad);
        const py = h - pad - (lp0[i] + shift - lpMin) / (lpMax - lpMin) * (h - 2 * pad);
        if (i === 0) insetContext.moveTo(px, py); else insetContext.lineTo(px, py);
      });
      insetContext.stroke();
      insetContext.globalAlpha = 1;
    }

    function redshiftAt(time) {
      const cycle = FORM + HOLD + FADE;
      const t = time % cycle;
      const forming = Math.min(t / FORM, 1);
      const progress = 1 - Math.pow(1 - forming, 1.6);                  // slower as the web settles
      const a = Math.exp(Math.log(A_START) * (1 - progress));           // uniform in ln a
      const fade = t < 1.0 ? t / 1.0 : t > FORM + HOLD ? Math.max(0, 1 - (t - FORM - HOLD) / FADE) : 1;
      return { z: 1 / a - 1, fade };
    }

    function frame(now) {
      eased.x += (pointer.x - eased.x) * 0.04;
      eased.y += (pointer.y - eased.y) * 0.04;
      const { z, fade } = still ? { z: 0, fade: 1 } : redshiftAt(now / 1000);
      const growth = interp(z, meta.z, meta.growth);
      drawField(growth, fade);
      drawSpectrum(growth, fade);
      if (label) label.textContent = `z = ${z < 9.95 ? z.toFixed(1) : z.toFixed(0)}`;
      if (!still && visible) requestAnimationFrame(frame);
    }

    let visible = true;
    new IntersectionObserver(([entry]) => {
      const was = visible;
      visible = entry.isIntersecting;
      if (visible && !was && !still) requestAnimationFrame(frame);
    }).observe(canvas);
    canvas.parentElement.addEventListener("pointermove", (event) => {
      const box = canvas.getBoundingClientRect();
      pointer.x = (event.clientX - box.left) / box.width - 0.5;
      pointer.y = (event.clientY - box.top) / box.height - 0.5;
      if (still) requestAnimationFrame(frame);
    });
    window.addEventListener("resize", () => { resize(); if (still) requestAnimationFrame(frame); });
    resize();
    requestAnimationFrame(frame);
  }

  if (typeof document$ !== "undefined") document$.subscribe(start);
  else document.addEventListener("DOMContentLoaded", start);
})();
