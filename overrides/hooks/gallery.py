"""The tutorials as a gallery: on the site, the tutorials page shows each notebook as a card (its first figure, its
title, the line of its "At a glance" box that says what it shows) in place of the tables of tutorials/README.md,
which GitHub keeps showing.

Everything comes from the notebooks themselves: the title from the site's navigation, the text from the notebook's
"At a glance" box ("Result" for CCL's examples, whose "What" is the same for all), the thumbnail from its first
figure, written after the build. A notebook without a figure gets the icon of a table.
"""

import base64
import io
import json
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
THUMBNAIL = (560, 350)  # pixels, 16:10
TABLE_ICON = (
    '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M5 4h14a2 2 0 0 1 2 2v12a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V6a2 2'
    ' 0 0 1 2-2m0 4v4h6V8H5m8 0v4h6V8h-6m-8 6v4h6v-4H5m8 0v4h6v-4h-6Z"/></svg>'
)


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


def _glance(notebook, field):
    first = "".join(json.loads(notebook.read_text())["cells"][0]["source"])
    match = re.search(rf"<li><b>{field}:</b>(.*?)</li>", first, re.S)
    text = re.sub(r"\s+", " ", match.group(1)).strip() if match else ""
    return text[:1].upper() + text[1:]


def _thumbnail_name(path):
    return path.removesuffix(".ipynb").replace("/", "-") + ".png"


def _first_figure(notebook):
    for cell in json.loads(notebook.read_text())["cells"]:
        for output in cell.get("outputs", []):
            data = output.get("data", {}).get("image/png")
            if data:
                return base64.b64decode("".join(data) if isinstance(data, list) else data)
    return None


def _cards(paths, titles, tutorials):
    cards = []
    for path in paths:
        notebook = tutorials / path
        text = _glance(notebook, "Result" if path.startswith("ccl_examples/") else "What")
        title = titles.get(path, path)
        if _first_figure(notebook):
            picture = f'<img src="../assets/gallery/{_thumbnail_name(path)}" alt="" loading="lazy">'
        else:
            picture = f'<span class="bz-gallery__icon">{TABLE_ICON}</span>'
        href = path.removesuffix(".ipynb") + "/"
        cards.append(
            f'<a class="bz-gallery__card" href="{href}">{picture}<span class="bz-gallery__title">{title}</span>'
            f'<span class="bz-gallery__text">{text}</span></a>'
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
        cards = _cards(_notebooks(tutorials, SECTIONS[name]), titles, tutorials)
        lines = body.split("\n")
        table = [i for i, line in enumerate(lines) if line.startswith("|")]
        if table:  # the cards in place of the table
            body = "\n".join(lines[: table[0]]) + "\n" + cards + "\n".join(lines[table[-1] + 1 :])
        else:  # after the section's text
            body = body.rstrip("\n") + "\n\n" + cards + "\n"
        out += [heading, body]
    return "".join(out)


def on_post_build(config):
    from PIL import Image, ImageOps  # noqa: PLC0415 (matplotlib's dependency, only for the site)

    tutorials = Path(config["docs_dir"]) / "tutorials"
    folder = Path(config["site_dir"]) / "assets" / "gallery"
    folder.mkdir(parents=True, exist_ok=True)
    for patterns in SECTIONS.values():
        for path in _notebooks(tutorials, patterns):
            figure = _first_figure(tutorials / path)
            if figure is None:
                continue
            image = Image.open(io.BytesIO(figure)).convert("RGBA")
            white = Image.new("RGBA", image.size, "white")
            image = Image.alpha_composite(white, image).convert("RGB")
            ImageOps.fit(image, THUMBNAIL, Image.Resampling.LANCZOS, centering=(0.5, 0.4)).save(
                folder / _thumbnail_name(path), optimize=True
            )
