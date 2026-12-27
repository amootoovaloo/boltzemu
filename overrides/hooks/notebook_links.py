"""Links between pages inside the notebooks, rewritten to the pages' URLs.

A notebook's markdown links to other files as they sit in the repository (``../checks/01_against_class.ipynb``,
``../installation.md``), which is what Jupyter and GitHub follow. mkdocs-jupyter leaves them unchanged, but on the
site each notebook is a folder of its own (``tutorials/checks/01_against_class/``): this hook points each link at
that page.
"""

import posixpath
import re

LINK = re.compile(r'href="(?!https?:|mailto:|#|/)([^"#?]+?)\.(ipynb|md)(#[^"]*)?"')


def on_page_content(html, page, config, files):
    if not page.file.src_uri.endswith(".ipynb"):
        return html

    def page_url(match):
        path, _, fragment = match.groups()
        folder, name = posixpath.split(path)
        target = folder if name in ("README", "index") else path
        url = "../" + (target + "/" if target else "")
        return f'href="{url}{fragment or ""}"'

    return LINK.sub(page_url, html)
