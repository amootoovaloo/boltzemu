"""Glossary terms as tooltips: on every page, the first use of a term of the glossary in the prose is marked, and
hovering it shows the term's definition, taken from docs/guide/glossary.md (the one place the definitions are
written).

Only text in paragraphs, list items, definitions and table cells is marked: never in code, maths, links, headings,
the navigation or the glossary itself. The definition is shown as plain text, its LaTeX turned into the nearest
Unicode.
"""

import re
from pathlib import Path

from bs4 import BeautifulSoup, NavigableString

# glossary entry -> the phrases that mark it in the text (case ignored); entries left out are too common a word
# ("Emulator", "Set", "Correction", "Tracer") or maths and code
PHRASES = {
    "Transfer function": ["transfer function"],
    "Eisenstein & Hu": ["Eisenstein & Hu"],
    "Training box": ["training box"],
    "Principal components": ["principal components", "PCA"],
    "Mass split": ["mass split"],
    "Growth factor": ["growth factor"],
    "Halofit": ["halofit"],
    "HMcode-2020": ["HMcode-2020"],
    "Baryonic feedback": ["baryonic feedback"],
    "Angular power spectrum": ["angular power spectrum", "angular power spectra"],
    "Limber approximation": ["Limber approximation", "Limber"],
    "FKEM": ["FKEM"],
    "FFTLog": ["FFTLog"],
    "Intrinsic alignments": ["intrinsic alignments", "TATT", "NLA"],
    "Halo model": ["halo model"],
    "Mass function": ["mass function", "mass functions"],
    "Galaxy bias": ["galaxy bias"],
    "Eulerian and Lagrangian perturbation theory": ["perturbation theory"],
    "Fisher matrix": ["Fisher matrix"],
}
BLOCKS = {"p", "li", "dd", "td"}
NEVER = {"a", "code", "pre", "abbr", "kbd", "h1", "h2", "h3", "h4", "h5", "h6", "script", "style", "nav", "button"}
NEVER_CLASSES = {"arithmatex", "highlight", "md-nav", "jp-InputArea", "md-annotation", "bz-fold__toggle", "md-footer"}

SYMBOLS = {
    r"\sum": "Σ",
    r"\nu": "ν",
    r"\sigma": "σ",
    r"\Omega": "Ω",
    r"\omega": "ω",
    r"\ell": "ℓ",
    r"\chi": "χ",
    r"\mu": "μ",
    r"\Sigma": "Σ",
    r"\gamma": "γ",
    r"\kappa": "κ",
    r"\delta": "δ",
    r"\Delta": "Δ",
    r"\Lambda": "Λ",
    r"\alpha": "α",
    r"\beta": "β",
    r"\pi": "π",
    r"\rho": "ρ",
    r"\theta": "θ",
    r"\le": "≤",
    r"\ge": "≥",
    r"\times": "×",
    r"\approx": "≈",
    r"\propto": "∝",
    r"\infty": "∞",
    r"\pm": "±",
    r"\to": "→",
    r"\ldots": "…",
    r"\log": "log",
}
SUPERSCRIPTS = str.maketrans("0123456789-+", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺")


def _plain_maths(tex):
    """A short LaTeX expression as plain text: Greek letters and symbols in Unicode, no braces or spacing commands."""
    tex = re.sub(r"\\(mathrm|text|mathbf|rm|operatorname)\{([^{}]*)\}", r"\2", tex)
    for name, symbol in sorted(SYMBOLS.items(), key=lambda item: -len(item[0])):
        tex = re.sub(re.escape(name) + r"(?![A-Za-z])", symbol, tex)
    tex = re.sub(r"\^\{([^{}]*)\}|\^(\S)", lambda m: (m.group(1) or m.group(2)).translate(SUPERSCRIPTS), tex)
    tex = re.sub(r"_\{([^{}]*)\}|_(\S)", lambda m: m.group(1) or m.group(2), tex)
    tex = re.sub(r"\\[,;!: ]", " ", tex).replace("\\", "")
    return re.sub(r"[{}]", "", tex).strip()


def _plain(markdown):
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", markdown)  # links: their text
    text = re.sub(r"\$([^$]+)\$", lambda m: _plain_maths(m.group(1)), text)
    text = text.replace("`", "")
    return re.sub(r"\s+", " ", text).strip()


def _definitions(docs_dir):
    """{entry: plain definition} from the glossary's definition list ("Term" then ":   definition", indented)."""
    lines = (Path(docs_dir) / "guide" / "glossary.md").read_text().splitlines()
    found = {}
    for i, line in enumerate(lines):
        if not line.startswith(":   ") or i == 0:
            continue
        term, body = lines[i - 1].strip(), [line[4:]]
        for following in lines[i + 1 :]:
            if not following.startswith("    "):
                break
            body.append(following.strip())
        found[term] = _plain(" ".join(body))
    return found


_TERMS = None


def on_config(config):
    global _TERMS
    definitions = _definitions(config["docs_dir"])
    terms = []
    for entry, phrases in PHRASES.items():
        definition = next((text for term, text in definitions.items() if term.startswith(entry)), None)
        if definition is None:
            continue
        for phrase in phrases:
            terms.append((entry, phrase, definition))
    # the longest phrases first, so that "Limber approximation" is found before "Limber"
    _TERMS = sorted(terms, key=lambda term: -len(term[1]))
    return config


def _allowed(node):
    block = False
    for parent in node.parents:
        if parent.name in NEVER or NEVER_CLASSES & set(parent.get("class") or []):
            return False
        if parent.name and parent.name.startswith("mjx"):
            return False
        block = block or parent.name in BLOCKS
    return block


def on_page_content(html, page, config, files):
    if not _TERMS or page.file.src_uri in ("guide/glossary.md", "index.md"):
        return html
    soup = BeautifulSoup(html, "html.parser")
    marked = set()
    for entry, phrase, definition in _TERMS:
        if entry in marked:
            continue
        pattern = re.compile(r"(?<![\w-])" + re.escape(phrase) + r"(?![\w-])", re.IGNORECASE)
        for node in soup.find_all(string=pattern):
            if not isinstance(node, NavigableString) or not _allowed(node):
                continue
            match = pattern.search(node)
            before, word, after = node[: match.start()], match.group(0), node[match.end() :]
            abbr = soup.new_tag("abbr", attrs={"title": f"{entry}: {definition}", "class": "bz-term"})
            abbr.string = word
            node.replace_with(*(part for part in (before, abbr, after) if part))
            marked.add(entry)
            break
    return str(soup)
