"""The notebooks' figures and styles as files. mkdocs-jupyter embeds each figure in its page as base64 PNG (and the
full-size viewer, glightbox, links to a second copy), and JupyterLab's stylesheet (about 600 kB) in every notebook
page. After the build:

- each figure of a tutorial page is written once, as lossless WebP (the same pixels, about half the bytes), and
  loaded lazily, as it comes into view;
- each large style block is written once, as a stylesheet that the pages share and the browser caches, and linked
  where the block was, so the order of the styles is kept.

The notebooks are unchanged: Jupyter, GitHub and Colab show their figures as before. A figure is encoded once and
kept in .cache/figures/ by the hash of its PNG, so a rebuild encodes only new figures.
"""

import base64
import hashlib
import io
import posixpath
import re
from pathlib import Path

DATA = re.compile(r"data:image/png;base64,([A-Za-z0-9+/=]+)")
STYLE = re.compile(r"<style[^>]*>(.*?)</style>", re.S)
FIGURES = "assets/figures"
STYLES = "assets/notebook"
LARGE = 2000  # characters: a style block larger than this goes to a shared file


def _webp(png, name, cache):
    from PIL import Image  # noqa: PLC0415 (matplotlib's dependency, only for the site)

    cached = cache / name
    if not cached.exists():
        cache.mkdir(parents=True, exist_ok=True)
        buffer = io.BytesIO()
        Image.open(io.BytesIO(png)).save(buffer, "WEBP", lossless=True, quality=100, method=6)
        cached.write_bytes(buffer.getvalue())
    return cached.read_bytes()


def _figures(text, site, page, cache):
    names = {}
    for encoded in dict.fromkeys(DATA.findall(text)):
        png = base64.b64decode(encoded)
        name = hashlib.sha256(png).hexdigest()[:20] + ".webp"
        target = site / FIGURES / name
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(_webp(png, name, cache))
        names[encoded] = posixpath.relpath(f"{FIGURES}/{name}", page)
    text = DATA.sub(lambda match: names[match.group(1)], text)
    # the figures load as they come into view, and decode off the main thread
    return re.sub(
        r'<img (?![^>]*loading=)([^>]*src="[^"]*' + re.escape(FIGURES) + r"/)",
        r'<img loading="lazy" decoding="async" \1',
        text,
    )


def _styles(text, site, page):
    def shared(match):
        css = match.group(1)
        if len(css) < LARGE:
            return match.group(0)
        name = hashlib.sha256(css.encode()).hexdigest()[:20] + ".css"
        target = site / STYLES / name
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(css)
        return f'<link rel="stylesheet" href="{posixpath.relpath(f"{STYLES}/{name}", page)}">'

    return STYLE.sub(shared, text)


def on_post_build(config):
    site = Path(config["site_dir"])
    cache = Path(config["config_file_path"]).parent / ".cache" / "figures"
    for html in (site / "tutorials").rglob("index.html"):
        text = html.read_text()
        if "jupyter-wrapper" not in text:
            continue
        page = html.parent.relative_to(site).as_posix()
        html.write_text(_styles(_figures(text, site, page, cache), site, page))
