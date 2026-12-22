// The cover's simulation (scripts/make_cover_simulation.py): play the loop, and keep the redshift label in step
// with the frame shown. With reduced motion the video stays on its poster, the web at z = 0.
(function () {
  async function start() {
    const video = document.getElementById("bz-hero-video");
    const label = document.getElementById("bz-hero-redshift");
    if (!video || video.dataset.started) return;
    video.dataset.started = "1";
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    let timeline = null;
    try {
      timeline = await (await fetch(video.dataset.timeline)).json();
    } catch (error) {
      timeline = null;
    }
    const show = () => {
      if (!timeline || !label) return;
      const frame = Math.min(timeline.z.length - 1, Math.floor(video.currentTime * timeline.fps));
      const z = timeline.z[Math.max(frame, 0)];
      label.textContent = `z = ${z < 9.95 ? z.toFixed(1) : z.toFixed(0)}`;
    };
    if ("requestVideoFrameCallback" in video) {
      const each = () => { show(); video.requestVideoFrameCallback(each); };
      video.requestVideoFrameCallback(each);
    } else {
      video.addEventListener("timeupdate", show);
    }
    video.play().catch(() => {});                         // autoplay may be refused: the poster stays
  }
  if (typeof document$ !== "undefined") document$.subscribe(start);
  else document.addEventListener("DOMContentLoaded", start);
})();
