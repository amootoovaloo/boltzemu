// Notebook figures come with a placeholder alt text from nbconvert: name each after the section it is in, so that
// screen readers announce what the figure shows.
document$.subscribe(() => {
  const headings = [...document.querySelectorAll(".md-content h1, .md-content h2, .md-content h3")];
  const placeholder = "No description has been provided for this image";
  document.querySelectorAll(".jp-OutputArea-output img").forEach((img) => {
    if (img.alt && img.alt !== placeholder) return;
    const before = headings.filter(
      (h) => h.compareDocumentPosition(img) & Node.DOCUMENT_POSITION_FOLLOWING
    );
    const heading = before[before.length - 1];
    const title = heading ? heading.textContent.replace("¶", "").trim() : document.title;
    img.alt = "Figure: " + title;
  });
});
