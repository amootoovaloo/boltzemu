// A download button on every notebook page, beside the title, for the .ipynb that mkdocs-jupyter copies next to
// the page (include_source).
document$.subscribe(() => {
  const inner = document.querySelector(".md-content__inner");
  if (!inner || !document.querySelector(".jupyter-wrapper") || inner.querySelector(".bz-download")) return;
  const parts = location.pathname.replace(/\/(index\.html)?$/, "").split("/");
  const name = parts[parts.length - 1];
  const link = document.createElement("a");
  link.className = "md-content__button md-icon bz-download";
  link.href = name + ".ipynb";
  link.setAttribute("download", name + ".ipynb");
  link.title = "Download the notebook";
  link.innerHTML =
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><path d="M5 20h14v-2H5m14-9h-4V3H9v6H5l7 7z"/></svg>';
  inner.prepend(link);
});
