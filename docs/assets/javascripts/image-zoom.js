// Click a screenshot to see it at full size; click again, or press Esc, to close.
//
// The content column shows the user guides' 1040px app screenshots at about two thirds of
// their size, where the app's own text is hard to read. A plugin (mkdocs-glightbox) would do
// this too, but the docs toolchain is installed on every user's machine to build the offline
// docs, so a new plugin would break that build for anyone who updated without reinstalling.
// This file needs nothing, and works over file:// like the rest of the offline site.
(function () {
  "use strict";

  function close(overlay) {
    overlay.remove();
    document.removeEventListener("keydown", overlay._onKey);
  }

  function open(img) {
    var overlay = document.createElement("div");
    overlay.className = "image-zoom-overlay";
    overlay.setAttribute("role", "dialog");
    overlay.setAttribute("aria-label", img.alt || "Enlarged image");
    var big = document.createElement("img");
    big.src = img.currentSrc || img.src;
    big.alt = img.alt;
    overlay.appendChild(big);
    overlay.addEventListener("click", function () {
      close(overlay);
    });
    overlay._onKey = function (event) {
      if (event.key === "Escape") close(overlay);
    };
    document.addEventListener("keydown", overlay._onKey);
    document.body.appendChild(overlay);
  }

  function mark(img) {
    // Only an image shown smaller than it is gains anything, and one inside a link keeps
    // the link's behavior.
    if (img.closest("a") || img.naturalWidth <= img.clientWidth + 1) return;
    img.classList.add("image-zoom");
    img.setAttribute("tabindex", "0");
    img.setAttribute("title", "Click to enlarge");
    img.addEventListener("click", function () {
      open(img);
    });
    img.addEventListener("keydown", function (event) {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        open(img);
      }
    });
  }

  function setup() {
    document.querySelectorAll(".md-content article img").forEach(function (img) {
      if (img.complete) mark(img);
      else img.addEventListener("load", function () { mark(img); }, { once: true });
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", setup);
  } else {
    setup();
  }
})();
