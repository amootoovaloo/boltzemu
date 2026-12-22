// Notebook cells tagged "plot" (only drawing a figure): their code is folded under a toggle, the figure shown.
(function () {
  function fold() {
    document.querySelectorAll(".celltag_plot").forEach((cell) => {
      const input = cell.querySelector(".jp-Cell-inputWrapper");
      if (!input || input.parentElement.classList.contains("bz-fold")) return;
      const details = document.createElement("details");
      details.className = "bz-fold";
      const summary = document.createElement("summary");
      summary.textContent = "Plotting code";
      details.appendChild(summary);
      input.parentElement.insertBefore(details, input);
      details.appendChild(input);
    });
  }
  if (typeof document$ !== "undefined") document$.subscribe(fold); else document.addEventListener("DOMContentLoaded", fold);
})();
