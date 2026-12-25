(() => {
  "use strict";
  const config = window.LIVE_DEMOS || { featured: {}, samples: [] };
  const makeEl = (tag, className, text) => {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text) node.textContent = text;
    return node;
  };
  function renderDemo(demo = {}) {
    const card = makeEl("article", "demo-card");
    const frame = makeEl("div", "media-frame");
    if (demo.src) {
      frame.classList.add("has-media");
      const video = makeEl("video", "");
      video.src = demo.src;
      video.controls = true;
      video.preload = "metadata";
      video.playsInline = true;
      video.setAttribute("aria-label", demo.title || "デモ動画");
      if (demo.poster) video.poster = demo.poster;
      frame.append(video);
    } else {
      const placeholder = makeEl("div", "placeholder");
      const icon = makeEl("span", "placeholder-icon");
      icon.setAttribute("aria-hidden", "true");
      placeholder.append(icon, makeEl("span", "placeholder-text", "動画準備中"));
      frame.append(placeholder);
    }
    card.append(frame);
    if (demo.title) card.append(makeEl("h3", "demo-title", demo.title));
    if (demo.description) card.append(makeEl("p", "demo-description", demo.description));
    return card;
  }
  const featured = document.getElementById("featured-demo");
  const grid = document.getElementById("demo-grid");
  featured.append(renderDemo(config.featured));
  (config.samples || []).forEach(demo => grid.append(renderDemo(demo)));
  // 複数動画を同時に再生しない。
  document.addEventListener("play", e => {
    if (e.target.tagName === "VIDEO") {
      document.querySelectorAll("video").forEach(v => { if (v !== e.target) v.pause(); });
    }
  }, true);

  const dialog = document.getElementById("image-dialog");
  const image = document.getElementById("dialog-image");
  const title = document.getElementById("dialog-title");
  const close = document.getElementById("close-dialog");
  let opener = null;
  document.querySelectorAll("[data-zoom]").forEach(button => {
    button.addEventListener("click", () => {
      const original = button.querySelector("img");
      image.src = original.currentSrc || original.src;
      image.alt = original.alt;
      title.textContent = button.getAttribute("aria-label").replace("の図を拡大", "");
      opener = button;
      dialog.showModal();
      dialog.querySelector(".dialog-content").scrollTo(0, 0);
      close.focus();
    });
  });
  close.addEventListener("click", () => dialog.close());
  dialog.addEventListener("click", e => { if (e.target === dialog) dialog.close(); });
  dialog.addEventListener("close", () => {
    if (opener) opener.focus({ preventScroll: true });
    opener = null;
  });
})();
