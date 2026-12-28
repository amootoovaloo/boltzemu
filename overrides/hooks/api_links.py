"""Names in code linked to the API reference: on the guide pages and in the tutorials, inline code that names
boltzemu's public objects (`bp.Cosmology`, `bp.angular_cl(...)`, `bp.halos.HMCalculator`) links to its entry.

The entries come from the inventory mkdocstrings writes (objects.inv), after the build. `bp.` is boltzemu; `ccl.`
is left as it is, since on these pages it is CCL as often as boltzemu's CCL names. Code blocks, headings, links and
the API pages themselves are left unchanged.
"""

import posixpath
import re
import zlib
from pathlib import Path

from bs4 import BeautifulSoup

NAME = re.compile(r"^(?:bp|boltzemu)\.([A-Za-z_][\w.]*)(\(.*\))?$")
NEVER = {"a", "pre", "h1", "h2", "h3", "h4", "h5", "h6", "nav", "script", "style"}


def _inventory(site):
    data = (site / "objects.inv").read_bytes()
    body = zlib.decompress(data.split(b"\n", 4)[4]).decode()
    entries = {}
    for line in body.splitlines():
        name, _, _, uri, _ = line.split(" ", 4)
        entries[name] = uri.replace("$", name) if uri.endswith("$") else uri
    return entries


def _target(code, entries):
    match = NAME.match(code.strip())
    if not match:
        return None
    path = match.group(1)
    for prefix in ("boltzemu.", "boltzemu.jaxccl."):
        if prefix + path in entries:
            return entries[prefix + path]
    return None


def on_post_build(config):
    site = Path(config["site_dir"])
    if not (site / "objects.inv").exists():
        return
    entries = _inventory(site)
    for html in site.rglob("index.html"):
        page = html.parent.relative_to(site).as_posix()
        if page.startswith("api") or page in (".", "search"):
            continue
        text = html.read_text()
        if "<code" not in text:
            continue
        soup = BeautifulSoup(text, "html.parser")
        content = soup.select_one(".md-content")
        if content is None:
            continue
        changed = False
        for code in content.find_all("code"):
            if any(parent.name in NEVER for parent in code.parents):
                continue
            uri = _target(code.get_text(), entries)
            if uri is None:
                continue
            target, _, anchor = uri.partition("#")
            href = posixpath.relpath(target.rstrip("/") or ".", page) + "/" + (f"#{anchor}" if anchor else "")
            link = soup.new_tag("a", href=href)
            link["class"] = "bz-api-link"
            code.wrap(link)
            changed = True
        if changed:
            html.write_text(str(soup))
