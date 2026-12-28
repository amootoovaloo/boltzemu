// Notebook cells tagged "plot" draw a figure, "helper" define helpers, "calculation" compute what a table shows: on
// the site their code is folded under a "Plotting code", "Helper code" or "Calculation code" bar, their output
// shown. A button and a container rather than
// <details>, which Material styles as an admonition.
(function () {
  const ICON = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M8.7 16.6 4.1 12l4.6-4.6L7.3 6l-6 6 6 6 1.4-1.4Zm6.6 0 4.6-4.6-4.6-4.6L16.7 6l6 6-6 6-1.4-1.4Z"/></svg>';
  const LABELS = { plot: "Plotting code", helper: "Helper code", calculation: "Calculation code" };
  let count = 0;
  function fold() {
    Object.entries(LABELS).forEach(([tag, label]) => document.querySelectorAll(`.celltag_${tag}`).forEach((cell) => {
      const index = count++;
      const input = cell.querySelector(".jp-Cell-inputWrapper");
      if (!input || input.closest(".bz-fold")) return;
      const box = document.createElement("div");
      box.className = "bz-fold";
      const id = `bz-fold-${index}`;
      box.innerHTML = `<button type="button" class="bz-fold__toggle" aria-expanded="false" aria-controls="${id}">` +
        `${ICON}<span>${label}</span><span class="bz-fold__chevron" aria-hidden="true"></span></button>` +
        `<div class="bz-fold__body" id="${id}"><div class="bz-fold__inner"></div></div>`;
      input.parentElement.insertBefore(box, input);
      box.querySelector(".bz-fold__inner").appendChild(input);
      const button = box.querySelector("button");
      button.addEventListener("click", () => {
        const open = button.getAttribute("aria-expanded") !== "true";
        button.setAttribute("aria-expanded", String(open));
        box.classList.toggle("bz-fold--open", open);
      });
    }));
  }
  if (typeof document$ !== "undefined") document$.subscribe(fold); else document.addEventListener("DOMContentLoaded", fold);
})();
