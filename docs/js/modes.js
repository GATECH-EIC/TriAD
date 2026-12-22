// Section 04: the three modes side by side (AR, self-speculative, standalone diffusion).
// Each card shows the LoRA module (plugged in or not), which sublayers run, the attention pattern
// (Figure 5 of the paper), and the key facts. The self-speculative card alternates draft and verify.
(function () {
  const grid = document.getElementById("md-grid");
  if (!grid) return;
  const N = 36, FIRST = 20;

  const CARDS = [
    {
      key: "ar", name: "AR", g: "g = 0", gcls: "g0",
      sub: "Adapters off. The original Qwen3-8B, bit for bit.",
      lora: "out", loraTxt: ["LoRA adapters", "unplugged"],
      rows: [{ name: "Decode", tag: "g = 0", kind: "frozen" }],
      masks: [{ kind: "causal", cap: "causal AR" }],
      facts: [
        ["EXECUTED", "36 attention · 36 FFN"],
        ["OUTPUT", "Identical to Qwen3-8B"]
      ]
    },
    {
      key: "spec", name: "Self-speculative", g: "g = 1 → 0", gcls: "gm",
      sub: "Draft with adapters on. Verify with adapters off.",
      lora: "swap", loraTxt: ["LoRA adapters", ""],
      rows: [
        { name: "Draft", tag: "g = 1", kind: "draft", phase: "draft" },
        { name: "Verify", tag: "g = 0", kind: "frozen", phase: "verify" }
      ],
      masks: [{ kind: "context", cap: "draft: context-causal", phase: "draft" },
              { kind: "causal", cap: "verify: causal AR", phase: "verify" }],
      facts: [
        ["DRAFT", "Layers 20–35 · 16 attention · 8 FFN"],
        ["OUTPUT", "Greedy output identical to AR · 5.47× faster at T = 0"]
      ]
    },
    {
      key: "diff", name: "Diffusion", g: "g = 1", gcls: "g1",
      sub: "Adapters on in all 36 layers. No verifier.",
      lora: "in", loraTxt: ["LoRA adapters", "plugged in"],
      rows: [{ name: "Denoise", tag: "g = 1", kind: "diffusion" }],
      masks: [{ kind: "context", cap: "context-causal" }],
      facts: [
        ["EXECUTED", "36 attention · 28 FFN"],
        ["QUALITY", "70.7 avg vs 73.5 in AR mode"]
      ]
    }
  ];

  // Cell state for layer l in a row kind.
  function state(kind, l, sub) {
    if (kind === "frozen") return "fr";
    const late = l >= FIRST;
    const ffnSkipped = late && (l - FIRST) % 2 === 0; // layers 20, 22, ..., 34
    if (kind === "draft" && !late) return "off";
    if (sub === "ffn" && ffnSkipped) return "sk";
    return "ad";
  }

  // 9 x 9 attention patterns, as in Figure 5: c = causal cell, b = bidirectional cell, "" = masked.
  function cellKind(kind, q, k) {
    if (kind === "causal") return k <= q ? "c" : "";
    if (kind === "block") { const B = 3; return Math.floor(k / B) <= Math.floor(q / B) ? "b" : ""; }
    // context-causal: 6 context positions (causal), then a 3-position window
    const W = 6;
    if (q < W) return k <= q ? "c" : "";
    return k < W ? "c" : "b";
  }
  function maskHTML(m) {
    let cells = "";
    for (let q = 0; q < 9; q++) for (let k = 0; k < 9; k++) cells += `<i class="${cellKind(m.kind, q, k)}"></i>`;
    return `<figure class="md-mask"${m.phase ? ` data-phase="${m.phase}"` : ""}><div class="md-mini">${cells}</div><figcaption>${m.cap}</figcaption></figure>`;
  }

  // Small backbone figure: frozen weights + LoRA slot, with the LoRA module parked above or plugged in.
  function bbSVG(c) {
    const inCls = c.lora === "in" ? " in" : "";
    return `<svg class="md-bb" viewBox="0 0 200 100" aria-hidden="true">
      <rect class="md-park" x="124" y="2" width="64" height="44" rx="6"/>
      <text class="md-lt" x="116" y="20">${c.loraTxt[0]}</text>
      <text class="md-ls" x="116" y="34">${c.loraTxt[1]}</text>
      <rect class="md-fw" x="6" y="54" width="96" height="44" rx="6"/>
      <text class="md-fwt" x="54" y="72">Frozen</text>
      <text class="md-w" x="54" y="90">W<tspan class="md-wsub" dy="3">AR</tspan></text>
      <text class="md-plus" x="113" y="83">+</text>
      <rect class="md-slot" x="124" y="54" width="64" height="44" rx="6"/>
      <g class="md-cart${inCls}">
        <rect class="md-cbox" x="124" y="2" width="64" height="44" rx="6"/>
        <path class="md-lora" d="M134,7 H178 L168,22 H144 Z"/>
        <path class="md-lora" d="M144,26 H168 L178,41 H134 Z"/>
        <text class="md-ba" x="156" y="18">B</text><text class="md-ba" x="156" y="38">A</text>
      </g>
    </svg>`;
  }

  function rowHTML(r) {
    let cols = "";
    for (let l = 0; l < N; l++) {
      cols += `<div class="md-layer" title="Layer ${l}"><i class="md-c ${state(r.kind, l, "attn")}"></i><i class="md-c ${state(r.kind, l, "ffn")}"></i></div>`;
    }
    return `<div class="md-row"${r.phase ? ` data-phase="${r.phase}"` : ""}>
      <div class="md-rowlab"><b>${r.name}</b>${r.tag}</div>
      <div class="md-layers">${cols}</div>
    </div>`;
  }
  const idxHTML = () => {
    let s = "";
    for (let l = 0; l < N; l++) s += `<span>${[0, 20, 35].includes(l) ? l : ""}</span>`;
    return `<div class="md-idx">${s}</div>`;
  };

  grid.innerHTML = CARDS.map((c) => `
    <article class="md-card" data-mode="${c.key}">
      <div class="md-head"><h4>${c.name}</h4><span class="md-g ${c.gcls}">${c.g}</span></div>
      <p class="md-sub">${c.sub}</p>
      ${bbSVG(c)}
      <div class="md-strips">${c.rows.map(rowHTML).join("")}${idxHTML()}</div>
      <div class="md-masks">${c.masks.map(maskHTML).join("")}</div>
      <dl class="md-facts">${c.facts.map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`).join("")}</dl>
    </article>`).join("");

  // ---------- motion: the self-speculative card alternates draft and verify ----------
  const spec = grid.querySelector('[data-mode="spec"]');
  const specCart = spec.querySelector(".md-cart"), specState = spec.querySelector(".md-ls");
  function setPhase(ph) {
    spec.dataset.phase = ph;
    specCart.classList.toggle("in", ph === "draft");
    specState.textContent = ph === "draft" ? "draft · plugged in" : "verify · unplugged";
    spec.querySelectorAll("[data-phase]").forEach((el) => el.classList.toggle("dim", el.dataset.phase !== ph));
  }
  function pulse(card, sel) {
    card.querySelectorAll(sel + " .md-c").forEach((c, i) => {
      if (c.classList.contains("off")) return;
      setTimeout(() => { c.classList.remove("pulse"); void c.offsetWidth; c.classList.add("pulse"); }, Math.floor(i / 2) * 18);
    });
  }
  setPhase("draft");

  const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (reduce) return;
  let visible = false, tick = 0;
  const demo = document.getElementById("mode-demo");
  if ("IntersectionObserver" in window) {
    new IntersectionObserver((es) => { visible = es[0].isIntersecting; }, { threshold: 0.2 }).observe(demo);
  } else visible = true;
  const cards = grid.querySelectorAll(".md-card");
  setInterval(() => {
    if (!visible) return;
    const ph = tick % 2 === 0 ? "draft" : "verify";
    setPhase(ph);
    pulse(spec, `.md-row[data-phase="${ph}"]`);
    if (tick % 2 === 0) { pulse(cards[0], ".md-row"); setTimeout(() => pulse(cards[2], ".md-row"), 600); }
    tick++;
  }, 2400);
})();
