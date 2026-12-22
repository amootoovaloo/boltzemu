// The cover's star field: slow drift, a little parallax with the pointer; still if reduced motion is preferred.
(function () {
  function start() {
    const canvas = document.getElementById("bz-hero-animation");
    if (!canvas || canvas.dataset.started) return;
    canvas.dataset.started = "1";
    const context = canvas.getContext("2d");
    const still = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    let stars = [], width = 0, height = 0, pointer = {x: 0, y: 0}, eased = {x: 0, y: 0};

    function resize() {
      const ratio = window.devicePixelRatio || 1;
      width = canvas.clientWidth; height = canvas.clientHeight;
      canvas.width = width * ratio; canvas.height = height * ratio;
      context.setTransform(ratio, 0, 0, ratio, 0, 0);
      const count = Math.round(width * height / 2600);
      stars = Array.from({length: count}, () => ({
        x: Math.random() * width, y: Math.random() * height,
        depth: 0.2 + 0.8 * Math.random() ** 2,            // near stars are few, bright and fast
        phase: Math.random() * Math.PI * 2,
        warm: Math.random() < 0.12,
      }));
    }

    function draw(time) {
      context.clearRect(0, 0, width, height);
      eased.x += (pointer.x - eased.x) * 0.05; eased.y += (pointer.y - eased.y) * 0.05;
      for (const star of stars) {
        if (!still) {
          star.x -= 0.06 * star.depth;
          if (star.x < -2) star.x = width + 2;
        }
        const x = star.x + eased.x * 18 * star.depth, y = star.y + eased.y * 12 * star.depth;
        const twinkle = still ? 1 : 0.65 + 0.35 * Math.sin(time / 900 + star.phase);
        context.globalAlpha = Math.min(1, 0.25 + 0.75 * star.depth) * twinkle;
        context.fillStyle = star.warm ? "#ffd180" : "#e8eaf6";
        context.beginPath();
        context.arc(x, y, 0.4 + 1.3 * star.depth, 0, Math.PI * 2);
        context.fill();
      }
      if (!still) requestAnimationFrame(draw);
    }

    canvas.parentElement.addEventListener("pointermove", (event) => {
      const box = canvas.getBoundingClientRect();
      pointer.x = (event.clientX - box.left) / box.width - 0.5;
      pointer.y = (event.clientY - box.top) / box.height - 0.5;
      if (still) draw(0);
    });
    window.addEventListener("resize", () => { resize(); if (still) draw(0); });
    resize();
    requestAnimationFrame(draw);
  }
  if (typeof document$ !== "undefined") document$.subscribe(start); else document.addEventListener("DOMContentLoaded", start);
})();
