// The interactive power spectrum of the Quick glance page: boltzemu's linear and halofit P(k) today, computed on a
// grid of omega_cdm, the sum of the neutrino masses and w0 (scripts/make_pk_explorer.py, docs/assets/pk_explorer.json),
// interpolated in log P between the grid's points as the sliders move. Drawn in SVG, in the theme's colours.
(function () {
  const NS = "http://www.w3.org/2000/svg";
  const W = 640, H = 380, LEFT = 62, RIGHT = 14, TOP = 14, BOTTOM = 46;
  const X = [-4, 1], Y = [-0.5, 5.5];  // log10 k [1/Mpc], log10 P [Mpc^3]
  const COLOURS = { linear: "#257de0", halofit: "#f47230" };
  const PARAMETERS = [
    { key: "omega_cdm", label: "ω<sub>cdm</sub>", step: 0.001, digits: 3 },
    { key: "m_nu", label: "Σm<sub>ν</sub>", unit: " eV", step: 0.01, digits: 2 },
    { key: "w0", label: "w<sub>0</sub>", step: 0.01, digits: 2 },
  ];
  const SUPERSCRIPT = { "-": "⁻", 0: "⁰", 1: "¹", 2: "²", 3: "³", 4: "⁴", 5: "⁵", 6: "⁶", 7: "⁷", 8: "⁸", 9: "⁹" };

  const px = (x) => LEFT + ((x - X[0]) / (X[1] - X[0])) * (W - LEFT - RIGHT);
  const py = (y) => TOP + ((Y[1] - y) / (Y[1] - Y[0])) * (H - TOP - BOTTOM);
  const power = (n) => "10" + String(n).split("").map((c) => SUPERSCRIPT[c]).join("");

  function element(name, attributes, parent) {
    const node = document.createElementNS(NS, name);
    Object.entries(attributes || {}).forEach(([key, value]) => node.setAttribute(key, value));
    if (parent) parent.appendChild(node);
    return node;
  }

  // the place of value on a sorted axis: the node below and the weight of the one above
  function locate(axis, value) {
    let i = 0;
    while (i < axis.length - 2 && value > axis[i + 1]) i++;
    const t = Math.min(1, Math.max(0, (value - axis[i]) / (axis[i + 1] - axis[i])));
    return [i, t];
  }

  // log10 P at every k: trilinear in the three parameters
  function spectrum(table, axes, values) {
    const [[i, ti], [j, tj], [l, tl]] = ["omega_cdm", "m_nu", "w0"].map((key) => locate(axes[key], values[key]));
    return table[0][0][0].map((_, n) => {
      let sum = 0;
      for (const [a, wa] of [[i, 1 - ti], [i + 1, ti]])
        for (const [b, wb] of [[j, 1 - tj], [j + 1, tj]])
          for (const [c, wc] of [[l, 1 - tl], [l + 1, tl]]) sum += wa * wb * wc * table[a][b][c][n];
      return sum;
    });
  }

  function path(logk, logp) {
    return logk.map((x, n) => `${n ? "L" : "M"}${px(x).toFixed(1)},${py(Math.max(Y[0], Math.min(Y[1], logp[n]))).toFixed(1)}`).join("");
  }

  function axes(svg) {
    const frame = element("g", { class: "bz-explorer__axes" }, svg);
    element("rect", { x: LEFT, y: TOP, width: W - LEFT - RIGHT, height: H - TOP - BOTTOM }, frame);
    for (let n = X[0]; n <= X[1]; n++) {
      element("line", { x1: px(n), x2: px(n), y1: H - BOTTOM, y2: H - BOTTOM - 6 }, frame);
      element("text", { x: px(n), y: H - BOTTOM + 17, "text-anchor": "middle" }, frame).textContent = power(n);
    }
    for (let n = Math.ceil(Y[0]); n <= Math.floor(Y[1]); n++) {
      element("line", { x1: LEFT, x2: LEFT + 6, y1: py(n), y2: py(n) }, frame);
      element("text", { x: LEFT - 8, y: py(n) + 4, "text-anchor": "end" }, frame).textContent = power(n);
    }
    element("text", { x: (LEFT + W - RIGHT) / 2, y: H - 8, "text-anchor": "middle", class: "bz-explorer__label" }, frame)
      .textContent = "k  [Mpc⁻¹]";
    element("text", { x: 16, y: (TOP + H - BOTTOM) / 2, "text-anchor": "middle", class: "bz-explorer__label",
      transform: `rotate(-90 16 ${(TOP + H - BOTTOM) / 2})` }, frame).textContent = "P(k)  [Mpc³]";
  }

  function legend(svg) {
    const g = element("g", { class: "bz-explorer__legend" }, svg);
    [["linear", "linear"], ["halofit", "halofit"], ["fiducial", "fiducial cosmology"]].forEach(([kind, text], n) => {
      const y = TOP + 16 + 18 * n, x = W - RIGHT - 150;
      element("line", { x1: x, x2: x + 26, y1: y, y2: y, class: `bz-explorer__${kind === "fiducial" ? "fiducial" : "curve"}`,
        stroke: COLOURS[kind] || "" }, g);
      element("text", { x: x + 34, y: y + 4 }, g).textContent = text;
    });
  }

  async function build(box) {
    box.dataset.ready = "1";
    const scope = typeof __md_scope !== "undefined" ? __md_scope : new URL("..", location.href);
    const data = await (await fetch(new URL("assets/pk_explorer.json", scope))).json();
    const values = {};
    const fiducial = {};
    ["omega_cdm", "m_nu", "w0"].forEach((key, n) => { fiducial[key] = values[key] = data.fiducial[n]; });

    const controls = document.createElement("div");
    controls.className = "bz-explorer__controls";
    const outputs = {};
    PARAMETERS.forEach((p) => {
      const axis = data.axes[p.key];
      const label = document.createElement("label");
      label.innerHTML = `<span class="bz-explorer__name">${p.label}</span>`;
      const input = Object.assign(document.createElement("input"), {
        type: "range", min: axis[0], max: axis[axis.length - 1], step: p.step, value: values[p.key],
      });
      input.setAttribute("aria-label", p.key);
      const output = document.createElement("output");
      outputs[p.key] = () => (output.textContent = Number(values[p.key]).toFixed(p.digits) + (p.unit || ""));
      input.addEventListener("input", () => { values[p.key] = Number(input.value); draw(); });
      label.append(input, output);
      controls.appendChild(label);
    });
    const reset = Object.assign(document.createElement("button"), { type: "button", textContent: "Reset" });
    reset.className = "md-button bz-explorer__reset";
    reset.addEventListener("click", () => {
      Object.assign(values, fiducial);
      controls.querySelectorAll("input").forEach((input, n) => (input.value = fiducial[PARAMETERS[n].key]));
      draw();
    });
    controls.appendChild(reset);

    const svg = element("svg", { viewBox: `0 0 ${W} ${H}`, class: "bz-explorer__plot", role: "img",
      "aria-label": "boltzemu's linear and halofit power spectra today, for the cosmology set by the sliders" });
    axes(svg);
    const clip = element("clipPath", { id: "bz-explorer-clip" }, element("defs", {}, svg));
    element("rect", { x: LEFT, y: TOP, width: W - LEFT - RIGHT, height: H - TOP - BOTTOM }, clip);
    const curves = element("g", { "clip-path": "url(#bz-explorer-clip)" }, svg);
    const reference = {}, current = {};
    ["linear", "halofit"].forEach((kind) => {
      reference[kind] = element("path", { class: "bz-explorer__fiducial" }, curves);
      current[kind] = element("path", { class: "bz-explorer__curve", stroke: COLOURS[kind] }, curves);
    });
    legend(svg);
    ["linear", "halofit"].forEach((kind) => {
      reference[kind].setAttribute("d", path(data.log10_k, spectrum(data[`log10_P_${kind}`], data.axes, fiducial)));
    });

    function draw() {
      ["linear", "halofit"].forEach((kind) => {
        current[kind].setAttribute("d", path(data.log10_k, spectrum(data[`log10_P_${kind}`], data.axes, values)));
      });
      Object.values(outputs).forEach((show) => show());
    }
    box.append(controls, svg);
    draw();
  }

  function start() {
    document.querySelectorAll(".bz-explorer:not([data-ready])").forEach((box) => build(box));
  }
  if (typeof document$ !== "undefined") document$.subscribe(start); else document.addEventListener("DOMContentLoaded", start);
})();
