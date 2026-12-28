window.MathJax = {
  loader: {load: ["[tex]/boldsymbol"]},
  tex: {
    packages: {"[+]": ["boldsymbol"]},
    inlineMath: [["\\(", "\\)"], ["$", "$"]],
    displayMath: [["\\[", "\\]"], ["$$", "$$"]],
    processEscapes: true,
    processEnvironments: true
  },
  // an inline equation moves to the next line whole, rather than breaking at = or \in (MathJax 4's default)
  output: {linebreaks: {inline: false}},
  // pymdownx.arithmatex marks the math of the pages and docstrings; the notebooks' markdown cells hold raw $...$,
  // and the table of contents the raw \(...\) of headings with math
  options: {ignoreHtmlClass: ".*|", processHtmlClass: "arithmatex|jp-RenderedMarkdown|jp-MarkdownOutput|md-nav__link|md-ellipsis"}
};

document$.subscribe(() => {
  MathJax.startup.output.clearCache();
  MathJax.typesetClear();
  MathJax.texReset();
  MathJax.typesetPromise();
});

// Math that appears after the page is typeset, such as the tooltip of a code annotation, which Material builds
// when it is opened: typeset it when it is added to the page.
(function () {
  const pending = new Set();
  let scheduled = false;
  function flush() {
    scheduled = false;
    const nodes = [...pending].filter((node) => node.isConnected);
    pending.clear();
    if (nodes.length && window.MathJax && MathJax.typesetPromise) MathJax.typesetPromise(nodes);
  }
  new MutationObserver((mutations) => {
    for (const mutation of mutations) {
      for (const node of mutation.addedNodes) {
        if (node.nodeType !== 1 || node.closest("mjx-container")) continue;
        const math = node.matches(".arithmatex") ? [node] : node.querySelectorAll(".arithmatex");
        for (const element of math) {
          if (!element.querySelector("mjx-container")) pending.add(element);
        }
      }
    }
    if (pending.size && !scheduled) {
      scheduled = true;
      requestAnimationFrame(flush);
    }
  }).observe(document.body, {childList: true, subtree: true});
})();
