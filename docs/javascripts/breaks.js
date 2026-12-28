// Justified prose cannot break a long name in code (pyccl.CosmologyCalculator, transfer_function="boltzmann_class")
// or a long link: the name goes to the next line and the line before it is stretched. Break opportunities (<wbr>)
// after . _ ( , = / in such code and links keep the lines full; copied text is unchanged.
(function () {
  const SELECTOR = [".md-typeset p", ".md-typeset li", ".jp-RenderedMarkdown p", ".jp-RenderedMarkdown li"]
    .flatMap((block) => [`${block} code`, `${block} a`]).join(", ");
  const AFTER = /([._(,=/])/;
  function breakable(element) {
    // not in code blocks or maths, nor in a bullet of a table cell, which stays on one line
    if (element.dataset.bzBreaks || element.closest("pre, mjx-container, .arithmatex, td li")) return;
    const text = element.textContent;
    if (text.length < 16 || /\s/.test(text.trim())) return;               // short, or words that break already
    element.dataset.bzBreaks = "1";
    const walker = document.createTreeWalker(element, NodeFilter.SHOW_TEXT);
    const nodes = [];
    while (walker.nextNode()) nodes.push(walker.currentNode);
    for (const node of nodes) {
      const parts = node.textContent.split(AFTER);
      if (parts.length < 2) continue;
      const fragment = document.createDocumentFragment();
      parts.forEach((part, index) => {
        if (!part) return;
        fragment.appendChild(document.createTextNode(part));
        if (index % 2 === 1 && index < parts.length - 2) fragment.appendChild(document.createElement("wbr"));
      });
      node.replaceWith(fragment);
    }
  }
  function mark() {
    document.querySelectorAll(SELECTOR).forEach(breakable);
  }
  if (typeof document$ !== "undefined") document$.subscribe(mark); else document.addEventListener("DOMContentLoaded", mark);
})();
