// Page chrome: math, header state, outline highlight, BibTeX copy, reveal-on-scroll.
(function () {
  function renderMath() {
    if (window.renderMathInElement) {
      renderMathInElement(document.body, {
        delimiters: [{ left: "\\[", right: "\\]", display: true }, { left: "\\(", right: "\\)", display: false }],
        throwOnError: false
      });
    }
  }
  if (window.renderMathInElement) renderMath();
  else window.addEventListener("load", renderMath);

  const onScroll = () => document.body.classList.toggle("scrolled", window.scrollY > 20);
  window.addEventListener("scroll", onScroll, { passive: true });
  onScroll();

  // Outline: highlight the section in view.
  const links = [...document.querySelectorAll("#outline a")];
  const targets = links.map((a) => document.querySelector(a.getAttribute("href"))).filter(Boolean);
  if ("IntersectionObserver" in window) {
    const io = new IntersectionObserver((entries) => {
      entries.forEach((e) => {
        if (!e.isIntersecting) return;
        const id = e.target.id === "demo" ? "#tr-demo" : "#" + e.target.id; // the decoding replay is part of 01 Demo
        links.forEach((a) => a.classList.toggle("is-on", a.getAttribute("href") === id));
      });
    }, { rootMargin: "-45% 0px -50% 0px" });
    targets.forEach((t) => io.observe(t));
    const replayGrid = document.getElementById("demo");
    if (replayGrid) io.observe(replayGrid);

    // Fade sections in as they enter.
    const rv = new IntersectionObserver((entries) => {
      entries.forEach((e) => { if (e.isIntersecting) { e.target.classList.add("in"); rv.unobserve(e.target); } });
    }, { threshold: 0.08 });
    document.querySelectorAll(".section > *").forEach((n) => { n.classList.add("reveal"); rv.observe(n); });
  }

  // Affiliation logos: data-logo names a file in assets/logos/ (or a bare name to try .svg then .png).
  // If the file is missing, the text name stays.
  document.querySelectorAll(".affil[data-logo]").forEach((el) => {
    const name = el.textContent.trim();
    const tryLoad = (exts) => {
      if (!exts.length) return;
      const img = new Image();
      img.alt = name;
      img.title = name;
      img.onload = () => { el.textContent = ""; el.appendChild(img); el.classList.add("has-logo"); };
      img.onerror = () => tryLoad(exts.slice(1));
      img.src = `assets/logos/${file}.${exts[0]}`;
    };
    const file = el.dataset.logo;
    if (file.includes(".")) {
      const img = new Image();
      img.alt = name; img.title = name;
      img.onload = () => { el.textContent = ""; el.appendChild(img); el.classList.add("has-logo"); };
      img.src = `assets/logos/${file}`;
    } else tryLoad(["svg", "png"]);
  });

  // BibTeX copy.
  const btn = document.getElementById("copy-bib");
  if (btn) btn.addEventListener("click", async () => {
    const text = document.getElementById("bib-text").textContent;
    try { await navigator.clipboard.writeText(text); btn.textContent = "Copied"; }
    catch (e) { btn.textContent = "Select & copy"; }
    setTimeout(() => (btn.textContent = "Copy"), 1600);
  });
})();
