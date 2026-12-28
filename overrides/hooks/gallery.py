"""The tutorials as a gallery: on the site, the tutorials page shows each notebook as a small card (its central
equation, its title, what it shows in at most two lines) in place of the tables of tutorials/README.md, which GitHub
keeps showing. The title is the notebook's in the site's navigation; the equation and the description are in CARDS.
"""

import re
from pathlib import Path

PAGE = "tutorials/README.md"
SECTIONS = {  # heading of the README -> the notebooks it lists, in order
    "Start here": ["getting_started.ipynb"],
    "CCL's examples": ["ccl_examples/*.ipynb"],
    "Accuracy and speed": ["checks/*.ipynb"],
    "Emulators": ["emulation/*.ipynb"],
    "Observables": ["observables/*.ipynb"],
    "Inference": ["inference/*.ipynb"],
}
# each notebook's card: its central equation (LaTeX) and a description of at most two lines
CARDS = {
    "getting_started.ipynb": (
        r"P(k, z) \propto k^{n_s}\, T^2(k, z)\, D^2(z)",
        "A cosmology, its spectrum, distances and an angular spectrum.",
    ),
    "ccl_examples/01_distances.ipynb": (
        r"\chi(z) = \int_0^z \frac{c\, dz'}{H(z')}",
        "Distances, the expansion rate and the growth factor, against CCL.",
    ),
    "ccl_examples/02_power_spectrum.ipynb": (
        r"\Delta^2(k) = \frac{k^3 P(k)}{2\pi^2}",
        r"Linear and nonlinear spectra, $\sigma_8$.",
    ),
    "ccl_examples/03_cells_correlations.ipynb": (
        r"C_\ell = \int \frac{d\chi}{\chi^2}\, W_1 W_2\, P\!\left(\tfrac{\ell + 1/2}{\chi}\right)",
        "Angular spectra and correlation functions, against CCL.",
    ),
    "ccl_examples/04_generalized_tracers.ipynb": (
        r"\Delta_\ell(k) = \int d\chi\, K(\chi)\, T(k, \chi)\, j_\ell(k\chi)",
        "Tracers built from kernels and transfer functions.",
    ),
    "ccl_examples/05_halo_mass_function.ipynb": (
        r"\frac{dn}{d\ln M} = f(\sigma)\, \frac{\bar\rho}{M}\, \frac{d\ln \sigma^{-1}}{d\ln M}",
        "Mass functions and halo bias, against CCL.",
    ),
    "ccl_examples/06_halo_profiles.ipynb": (
        r"\rho(r) = \frac{\rho_s}{(r/r_s)(1 + r/r_s)^2}",
        "Halo profiles in real space, in Fourier space and projected.",
    ),
    "ccl_examples/07_halo_model_pk.ipynb": (
        r"P(k) = P_{1h}(k) + P_{2h}(k)",
        "The halo-model power spectrum, with its one and two halos, against CCL.",
    ),
    "ccl_examples/08_halo_model_ia.ipynb": (
        r"\bar\gamma(r) = a_{1h} \left(\frac{r}{r_\mathrm{vir}}\right)^{b}",
        "Intrinsic alignments of satellites in the halo model.",
    ),
    "ccl_examples/09_perturbation_theory.ipynb": (
        r"\delta_g = b_1 \delta + \tfrac{b_2}{2} \delta^2 + b_s s^2",
        "One-loop galaxy bias and alignments, against CCL.",
    ),
    "ccl_examples/10_baryons.ipynb": (
        r"P(k) = P_\mathrm{DMO}(k)\, S(k)",
        "Baryonic feedback on the matter spectrum, against CCL.",
    ),
    "ccl_examples/11_calculator_mode.ipynb": (
        r"\{a_i, k_j, P_{ij}\} \to P(k, a)",
        "A cosmology from tables of spectra and distances.",
    ),
    "ccl_examples/12_non_limber.ipynb": (
        r"C_\ell = \frac{2}{\pi} \int dk\, k^2 P(k)\, \Delta^2_\ell(k)",
        "Angular spectra beyond the Limber approximation, against CCL.",
    ),
    "ccl_examples/13_modified_gravity.ipynb": (
        r"\mu(a) = 1 + \mu_0 \frac{\Omega_\Lambda(a)}{\Omega_\Lambda}",
        r"$\mu$–$\Sigma$ modified gravity, against CCL.",
    ),
    "checks/01_against_class.ipynb": (
        r"\frac{P_\mathrm{emu}}{P_\mathrm{CLASS}} - 1",
        "The emulators against fresh CLASS runs, and their speed.",
    ),
    "checks/02_against_ccl.ipynb": (
        r"\frac{C_\ell^\mathrm{boltzemu}}{C_\ell^\mathrm{CCL}} - 1",
        "Every function against CCL, and CCL's own tests.",
    ),
    "emulation/01_emulator.ipynb": (
        r"\ln T = \ln T_\mathrm{EH} + \sum_i w_i(\theta)\, \phi_i(k, z)",
        r"How the $\Lambda$CDM emulator of CLASS is built.",
    ),
    "emulation/02_emulator_extensions.ipynb": (
        r"\theta = (\omega_c, \omega_b, h, \textstyle\sum m_\nu, w_0, w_a)",
        "The emulators with massive neutrinos and dark energy.",
    ),
    "emulation/03_train_your_own.ipynb": (r"\theta \mapsto \ln T(k, z)", "An emulator set for a box of your own."),
    "emulation/04_beyond_the_training_set.ipynb": (
        r"T(k) \to T(k) \left(1 - \frac{3K}{k^2}\right)",
        r"Curvature, $N_\mathrm{eff}$ and $T_\mathrm{CMB}$.",
    ),
    "emulation/05_neutrino_masses.ipynb": (
        r"m_2^2 = m_1^2 + \Delta m^2_{21}",
        "Neutrino splits and lists of masses, as in CCL.",
    ),
    "observables/01_ccl_comparison.ipynb": (
        r"\mathrm{Cov} = \mathrm{G} + \mathrm{cNG} + \mathrm{SSC}",
        "CMB lensing, the ISW effect and the non-Gaussian covariances.",
    ),
    "observables/02_gas_dust_alignments.ipynb": (
        r"y = \frac{\sigma_T}{m_e c^2} \int P_e\, dl",
        "Thermal SZ and the cosmic infrared background, in the halo model.",
    ),
    "observables/03_modified_gravity.ipynb": (
        r"\Sigma(a) = 1 + \Sigma_0 \frac{\Omega_\Lambda(a)}{\Omega_\Lambda}",
        "Modified gravity: the physics, and the derivatives of the shear spectrum.",
    ),
    "observables/04_beyond_limber.ipynb": (
        r"k = \frac{\ell + 1/2}{\chi}",
        "Where the Limber approximation holds, and its cost.",
    ),
    "observables/05_perturbation_theory.ipynb": (
        r"\gamma^I_{ij} = C_1 s_{ij} + C_2 (s s)_{ij}",
        "Galaxy bias and TATT alignments at one loop.",
    ),
    "observables/06_clusters.ipynb": (
        r"N = \Omega_s \int dz\, \frac{dV}{dz\, d\Omega} \int dM\, \frac{dn}{dM}",
        "Cluster counts, lensing by halos and the trispectrum of halos.",
    ),
    "observables/07_emulators_in_ccl.ipynb": (
        r"P_\mathrm{CCL}(k) = P_\mathrm{boltzemu}(k)",
        "pyccl run on the same cosmology, and pyccl run on the emulators.",
    ),
    "observables/08_hmcode.ipynb": (
        r"P = \left[P_{2h}^{\alpha} + P_{1h}^{\alpha}\right]^{1/\alpha}",
        "HMcode-2020 in JAX and its baryonic feedback, against CCL.",
    ),
    "observables/09_ccl_conveniences.ipynb": (
        r"\frac{\partial P_{ij}}{\partial \theta}",
        "Analytic fits, derivatives through tables, and CCL's other conveniences.",
    ),
    "observables/10_mira_titan.ipynb": (
        r"P_\mathrm{NL}(k \mid \theta)",
        "CosmicEmu and the Mira-Titan mass function, in JAX.",
    ),
    "observables/11_lagrangian_pt.ipynb": (
        r"\mathbf{x} = \mathbf{q} + \boldsymbol{\Psi}(\mathbf{q})",
        "Lagrangian perturbation theory in JAX, against velocileptors.",
    ),
    "observables/12_baccoemu_dark_emulator.ipynb": (
        r"\delta_g = \textstyle\sum_i b_i\, \mathcal{O}_i",
        "Baccoemu's spectra and hybrid bias, and the Dark Emulator.",
    ),
    "inference/01_derivatives.ipynb": (
        r"\frac{\partial C_\ell}{\partial \theta_\alpha}",
        "Exact derivatives in every parameter.",
    ),
    "inference/02_fisher_forecast.ipynb": (
        r"F_{\alpha\beta} = \partial_\alpha \mathbf{C}^\top \Sigma^{-1} \partial_\beta \mathbf{C}",
        "A 3×2pt Fisher forecast with nonlinear bias.",
    ),
}


def _titles(nav, found=None):
    """{notebook path under tutorials/: its title in the navigation}."""
    found = {} if found is None else found
    for item in nav or []:
        if isinstance(item, dict):
            for title, value in item.items():
                if isinstance(value, str) and value.startswith("tutorials/") and value.endswith(".ipynb"):
                    found[value.removeprefix("tutorials/")] = title
                elif isinstance(value, list):
                    _titles(value, found)
    return found


def _notebooks(tutorials, patterns):
    paths = []
    for pattern in patterns:
        paths += sorted(p.relative_to(tutorials).as_posix() for p in tutorials.glob(pattern))
    return paths


def _inline_maths(text):
    """$...$ in a description as MathJax's inline maths."""
    return re.sub(r"\$([^$]+)\$", r'<span class="arithmatex">\\(\1\\)</span>', text)


def _cards(paths, titles):
    cards = []
    for path in paths:
        equation, text = CARDS[path]
        href = path.removesuffix(".ipynb") + "/"
        cards.append(
            f'<a class="bz-gallery__card" href="{href}">'
            f'<span class="bz-gallery__equation"><span class="arithmatex">\\(\\displaystyle {equation}\\)</span></span>'
            f'<span class="bz-gallery__title">{titles.get(path, path)}</span>'
            f'<span class="bz-gallery__text">{_inline_maths(text)}</span></a>'
        )
    return '<div class="bz-gallery">\n' + "\n".join(cards) + "\n</div>\n"


def on_page_markdown(markdown, page, config, files):
    if page.file.src_uri != PAGE:
        return markdown
    tutorials = Path(config["docs_dir"]) / "tutorials"
    titles = _titles(config["nav"])
    parts = re.split(r"(?m)^(## .+)$", markdown)
    out = [parts[0]]
    for heading, body in zip(parts[1::2], parts[2::2]):
        name = heading[3:].strip()
        if name not in SECTIONS:
            out += [heading, body]
            continue
        cards = _cards(_notebooks(tutorials, SECTIONS[name]), titles)
        lines = body.split("\n")
        table = [i for i, line in enumerate(lines) if line.startswith("|")]
        if table:  # the cards in place of the table
            body = "\n".join(lines[: table[0]]) + "\n" + cards + "\n".join(lines[table[-1] + 1 :])
        else:  # after the section's text
            body = body.rstrip("\n") + "\n\n" + cards + "\n"
        out += [heading, body]
    return "".join(out)
