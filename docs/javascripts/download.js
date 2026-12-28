// Two buttons on every notebook page, beside the title: download the .ipynb (which mkdocs-jupyter copies next to
// the page, include_source), and open it on Google Colab, from the repository on GitHub. The notebooks that read the
// default set's CLASS runs, which live on the machine that built them, have no Colab button.
const LOCAL_DATA = ["tutorials/emulation/01_emulator", "tutorials/emulation/02_emulator_extensions"];

function button(href, title, path, download) {
  const link = document.createElement("a");
  link.className = "md-content__button md-icon bz-notebook-button";
  link.href = href;
  link.title = title;
  if (download) link.setAttribute("download", download);
  else link.target = "_blank";
  link.innerHTML = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><path d="${path}"/></svg>`;
  return link;
}

document$.subscribe(() => {
  const inner = document.querySelector(".md-content__inner");
  if (!inner || !document.querySelector(".jupyter-wrapper") || inner.querySelector(".bz-notebook-button")) return;
  const parts = location.pathname.replace(/\/(index\.html)?$/, "").split("/");
  const name = parts[parts.length - 1];
  // the page's path from the site's root: the notebook's path in the repository, without .ipynb
  // the site's root: Material's __md_scope, set on the first page; the config's base is relative to that first page,
  // which instant navigation (navigation.instant) keeps
  const config = JSON.parse(document.getElementById("__config").textContent);
  const scope = typeof __md_scope !== "undefined" ? __md_scope : new URL(config.base, location.href);
  const root = scope.pathname.replace(/\/?$/, "/");
  const page = location.pathname.replace(/\/(index\.html)?$/, "").slice(root.length);
  const source = document.querySelector("a.md-source");
  const repository = source && new URL(source.href).pathname.replace(/^\/|\.git$|\/$/g, "");
  if (repository && page.startsWith("tutorials/") && !LOCAL_DATA.includes(page)) {
    const colab = document.createElement("a");
    colab.className = "md-content__button bz-notebook-button bz-colab";
    colab.href = `https://colab.research.google.com/github/${repository}/blob/main/${page}.ipynb`;
    colab.target = "_blank";
    colab.rel = "noopener";
    colab.title = "Run this notebook on Google Colab";
    colab.textContent = "Open in Colab";
    inner.prepend(colab);
  }
  inner.prepend(button(name + ".ipynb", "Download the notebook", "M5 20h14v-2H5m14-9h-4V3H9v6H5l7 7z", name + ".ipynb"));
});
