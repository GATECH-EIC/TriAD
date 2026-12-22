// "One backbone, two roles": panel (a) of the paper's architecture figure, drawn as ONE backbone used twice.
// The LoRA adapters are a module that plugs into the frozen backbone for drafting (g = 1)
// and is unplugged for verification (g = 0), which leaves exactly the original AR model.
// One round: window -> plug in -> draft 16 tokens -> tokens go back into the window -> unplug
// -> verify -> commit the longest matching prefix (alpha = 3) plus the verifier token V4 -> V4 is the next anchor.
(function () {
  const wrap = document.getElementById("roles-svg");
  if (!wrap) return;
  const cap = document.getElementById("roles-cap");
  const pauseBtn = document.getElementById("roles-pause");

  const LOOP = 12, VBW = 1100;
  // Phase start times (seconds).
  const T = { win: 0, dock: 1.0, draft: 2.0, fill: 3.4, undock: 4.8, ver: 5.8, commit: 7.4, back: 8.6, hold: 10.0 };
  const CAP = {
    win: "<b>Window.</b> Each round starts from the anchor x<sub>n</sub>, the last committed token, and 15 mask tokens.",
    dock: "<b>Gate on, g = 1.</b> The LoRA adapters plug into the frozen backbone, and the window attends bidirectionally.",
    draft: "<b>Draft.</b> One pass over the anchor and the 15 masks proposes 16 draft tokens.",
    fill: "<b>Back into the window.</b> The 16 draft tokens take the place of the masks, after the anchor.",
    undock: "<b>Gate off, g = 0.</b> The adapters are unplugged. W<sub>AR</sub> + 0·BA is the original Qwen3-8B, with causal attention.",
    ver: "<b>Verify.</b> One causal pass of the original model checks all 16 draft tokens against its own predictions.",
    commit: "<b>Commit α + 1.</b> Keep the longest prefix that matches the AR prediction, plus the verifier's own token. Drop the rest.",
    back: "<b>Next round.</b> The verifier token becomes the next anchor, and the accepted tokens join the prefix."
  };

  // ---------- drawing helpers ----------
  const TW = 30, TH = 26, TY = 140;          // token size and row
  const m = (b, s) => `<tspan>${b}</tspan>` + (s ? `<tspan class="ro-sub" dy="3.5">${s}</tspan>` : "");
  function tok(id, x, content, cls, w) {
    const ww = w || TW;
    return `<g class="ro-tok ${cls}" id="${id}"><rect x="${x}" y="${TY}" width="${ww}" height="${TH}" rx="4"/>` +
      `<text class="ro-tt" x="${x + ww / 2}" y="${TY + 17}">${content}</text></g>`;
  }
  const dots = (id, x, cls, w) => tok(id, x, "…", "dots " + (cls || ""), w || TW);
  const MASK = `<tspan class="ro-mt">[M]</tspan>`;
  const arrow = (id, x1, x2) => `<path class="ro-arrow" id="${id}" d="M${x1},153 H${x2}" marker-end="url(#ro-head)"/>`;

  // Output slots (verify layout of panel (a)): alpha | verifier token | rejected suffix.
  const SX = { c1: 803, c2: 837, c3: 871, cv: 923, r1: 975, r2: 1005, r3: 1025 };

  wrap.innerHTML = `
<svg viewBox="0 0 ${VBW} 272" role="img" aria-label="One backbone, two roles. A single frozen backbone drafts with the LoRA adapters plugged in (gate g = 1, bidirectional attention) and proposes 16 draft tokens. The adapters are then unplugged (g = 0), leaving the original AR model, which verifies the draft tokens with causal attention, keeps the longest matching prefix of 3 tokens plus the verifier token V4, and drops the rest. V4 becomes the next anchor.">
  <defs>
    <marker id="ro-head" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L8,4 L0,8 z" class="ro-head"/></marker>
    <marker id="ro-head-b" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L8,4 L0,8 z" class="ro-head-b"/></marker>
  </defs>

  <!-- input window -->
  <g class="ro-area" id="ro-input">
    <rect class="ro-frame" x="6" y="96" width="318" height="120" rx="10"/>
    <text class="ro-lab strong" x="165" y="114">Input (current window)</text>
    <text class="ro-small red" x="175" y="134">anchor</text>
    <text class="ro-small" id="in-mlab" x="251" y="134">15 mask tokens</text>
    ${dots("in-0", 16)}
    ${tok("in-1", 50, m("x", "n−3"), "ctx")}
    ${tok("in-2", 84, m("x", "n−2"), "ctx")}
    ${tok("in-3", 118, m("x", "n−1"), "ctx")}
    ${tok("in-a", 160, m("x", "n"), "anchor")}
    ${tok("in-m1", 202, MASK, "mask")}${tok("in-m2", 236, "…", "mask")}${tok("in-m3", 270, MASK, "mask")}
    <path class="ro-brace" d="M202,170 v4 H300 v-4"/>
    <text class="ro-small" x="101" y="190">prefix x<tspan dy="3" class="ro-sub2">&lt;n</tspan></text>
  </g>

  ${arrow("ar-in", 324, 394)}

  <!-- LoRA dock (parking spot above the backbone) -->
  <rect class="ro-park" x="570" y="10" width="80" height="66" rx="8"/>
  <text class="ro-lab strong ro-end" x="560" y="36">LoRA adapters</text>
  <text class="ro-small ro-end" id="ro-cstate" x="560" y="51">unplugged · g = 0</text>

  <!-- the shared backbone -->
  <g class="ro-bb" id="ro-bb">
    <rect class="ro-bbox" x="396" y="86" width="310" height="146" rx="10"/>
    <text class="ro-head-t" x="410" y="107"><tspan id="ro-role">BACKBONE</tspan><tspan class="ro-headsub" dx="6">shared by both roles</tspan></text>
    <g class="ro-pill" id="ro-pill"><rect x="656" y="94" width="42" height="17" rx="8.5"/><text x="677" y="106" id="ro-gval">g = 0</text></g>
    <rect class="ro-fw" x="414" y="120" width="120" height="66" rx="6"/>
    <text class="ro-lab" x="474" y="142">Frozen</text>
    <text class="ro-lab" x="474" y="156">AR weights</text>
    <text class="ro-w" x="474" y="177">W<tspan class="ro-wsub" dy="3">AR</tspan></text>
    <text class="ro-plus" id="ro-plus" x="552" y="160">+</text>
    <rect class="ro-slot" x="570" y="120" width="80" height="66" rx="8"/>
    <text class="ro-small" id="ro-slotlab" x="610" y="151">no</text>
    <text class="ro-small" id="ro-slotlab2" x="610" y="163">adapter</text>
    <text class="ro-eq" id="ro-eq" x="551" y="208"></text>
    <text class="ro-attn" id="ro-attn" x="551" y="224"></text>
  </g>

  <!-- the LoRA module (moves between the dock and the backbone) -->
  <g class="ro-cart" id="ro-cart" transform="translate(570,10)">
    <rect class="ro-cbox" x="0" y="0" width="80" height="66" rx="8"/>
    <text class="ro-clab" x="40" y="13">LoRA</text>
    <path class="ro-lora" d="M14,18 H66 L54,37 H26 Z"/>
    <path class="ro-lora" d="M26,42 H54 L66,61 H14 Z"/>
    <text class="ro-ba" x="40" y="32">B</text><text class="ro-ba" x="40" y="56">A</text>
  </g>

  ${arrow("ar-out", 706, 762)}

  <!-- output -->
  <g class="ro-area" id="ro-out">
    <rect class="ro-frame" x="764" y="96" width="330" height="120" rx="10"/>
    <text class="ro-lab strong" id="o-title" x="929" y="114">Output</text>
    <g id="o-heads" class="ro-heads">
      <text class="ro-small dark" x="852" y="119">longest matching</text>
      <text class="ro-small dark" x="852" y="130">prefix α</text>
      <text class="ro-small dark" x="938" y="119">verifier</text>
      <text class="ro-small dark" x="938" y="130">token</text>
      <text class="ro-small dark" x="1015" y="119">rejected</text>
      <text class="ro-small dark" x="1015" y="130">suffix</text>
    </g>
    ${tok("c-1", SX.c1, m("d", "1"), "slot")}
    ${tok("c-2", SX.c2, m("d", "2"), "slot")}
    ${tok("c-3", SX.c3, m("d", "3"), "slot")}
    ${tok("c-v", SX.cv, m("V", "4"), "slot")}
    <g id="c-rej" class="ro-rej">
      ${tok("c-r1", SX.r1, m("d", "4"), "slot")}
      ${dots("c-r2", SX.r2, "slot", 18)}
      ${tok("c-r3", SX.r3, m("d", "16"), "slot")}
      <path class="ro-x" d="M977,142 L1053,164 M977,164 L1053,142"/>
    </g>
    <path class="ro-brace" id="c-brace" d="M803,172 v4 H953 v-4 M878,176 v4"/>
    <text class="ro-small dark" id="c-lab" x="878" y="193">commit α + 1 tokens</text>
  </g>

  <!-- return paths: draft tokens back into the window, and the next anchor -->
  <path class="ro-next" id="ro-next" d="M938,216 V244 H175 V170" marker-end="url(#ro-head-b)"/>
  <path class="ro-fill" id="ro-fill" d="M938,216 V244 H251 V184" marker-end="url(#ro-head-b)"/>
  <text class="ro-small blue" id="ro-plab" x="560" y="266">next anchor</text>
  <g class="ro-tok ro-mover" id="ro-mover"><rect y="-13" height="26" rx="4"/><text class="ro-tt" x="0" y="4"></text></g>
</svg>`;

  const $ = (id) => document.getElementById(id);
  const cls = (id, c, v) => $(id).classList.toggle(c, v);
  const setTok = (id, content, kind) => {
    const g = $(id);
    g.setAttribute("class", "ro-tok " + kind);
    g.querySelector("text").innerHTML = content;
  };
  const ease = (u) => (u <= 0 ? 0 : u >= 1 ? 1 : u < 0.5 ? 2 * u * u : 1 - Math.pow(-2 * u + 2, 2) / 2);
  const clamp01 = (u) => Math.max(0, Math.min(1, u));
  const fillPath = $("ro-fill"), fillLen = fillPath.getTotalLength();
  const nextPath = $("ro-next"), nextLen = nextPath.getTotalLength();
  const mover = $("ro-mover"), moverRect = mover.querySelector("rect"), moverText = mover.querySelector("text");
  const cart = $("ro-cart");

  // On narrow screens the figure scrolls sideways: keep the active stage in view.
  const scroller = wrap.parentElement, svgEl = wrap.querySelector("svg");
  const FOCUS = { win: 165, dock: 551, draft: 640, undock: 551, ver: 760, commit: 929, hold: 165 };
  let lastFocus = null;
  function follow(x, smooth) {
    const over = scroller.scrollWidth - scroller.clientWidth;
    if (over <= 2) return;
    const k = svgEl.getBoundingClientRect().width / VBW;
    const left = Math.max(0, Math.min(over, x * k - scroller.clientWidth / 2));
    scroller.scrollTo({ left, behavior: smooth ? "smooth" : "auto" });
  }

  function placeMover(path, len, u, kind, content, w) {
    const pt = path.getPointAtLength(ease(u) * len);
    mover.setAttribute("class", "ro-tok ro-mover " + kind);
    moverRect.setAttribute("x", -w / 2); moverRect.setAttribute("width", w);
    moverText.innerHTML = content;
    mover.setAttribute("transform", `translate(${pt.x},${pt.y})`);
    return pt.x;
  }

  // ---------- one frame at time t ----------
  let lastCap = "";
  function render(t) {
    const p = t < T.dock ? "win" : t < T.draft ? "dock" : t < T.fill ? "draft" : t < T.undock ? "fill"
      : t < T.ver ? "undock" : t < T.commit ? "ver" : t < T.back ? "commit" : t < T.hold ? "back" : "hold";
    const after = (x) => t >= x;

    // gate and the LoRA module: plugged in for drafting, unplugged for verifying
    const dockU = t < T.undock ? ease(clamp01((t - T.dock) / 0.8)) : 1 - ease(clamp01((t - T.undock) / 0.8));
    cart.setAttribute("transform", `translate(570,${10 + 110 * dockU})`);
    cart.classList.toggle("on", dockU > 0.5);
    $("ro-cstate").textContent = dockU > 0.5 ? "plugged in · g = 1" : "unplugged · g = 0";
    $("ro-slotlab").style.opacity = $("ro-slotlab2").style.opacity = 1 - dockU;
    cls("ro-plus", "on", dockU > 0.5);

    const role = t >= T.dock && t < T.undock ? "draft" : t >= T.undock && t < T.back ? "verify" : "idle";
    $("ro-bb").setAttribute("class", "ro-bb " + role + ((p === "draft" || p === "ver") ? " run" : ""));
    $("ro-role").textContent = role === "draft" ? "DRAFT" : role === "verify" ? "VERIFY" : "BACKBONE";
    $("ro-gval").textContent = role === "draft" ? "g = 1" : "g = 0";
    $("ro-eq").innerHTML = role === "draft"
      ? `W = W<tspan class="ro-wsub" dy="3">AR</tspan><tspan dy="-3"> + </tspan><tspan class="ro-on">1·BA</tspan>`
      : role === "verify"
        ? `W = W<tspan class="ro-wsub" dy="3">AR</tspan><tspan dy="-3" class="ro-offterm"> + 0·BA</tspan>`
        : `W = W<tspan class="ro-wsub" dy="3">AR</tspan><tspan dy="-3"> + g·BA</tspan>`;
    $("ro-attn").textContent = role === "draft" ? "bidirectional attention in the window"
      : role === "verify" ? "causal attention · the original Qwen3-8B" : "";
    $("ro-attn").setAttribute("class", "ro-attn " + role);

    // highlights and flowing arrows
    cls("ro-input", "on", p === "win" || p === "hold" || (p === "fill" && after(4.4)));
    cls("ro-out", "on", p === "commit");
    cls("ar-in", "flow", (t >= 2.0 && t < 2.6) || (t >= 5.9 && t < 6.5));
    cls("ar-out", "flow", (t >= 2.6 && t < 3.2) || (t >= 6.5 && t < 7.1));

    // output: draft tokens, then (after they move back) the verification result
    const showDraft = after(2.8) && t < 4.5, showVer = after(6.5);
    $("o-title").textContent = showDraft ? "16 draft tokens" : "Output";
    cls("o-title", "ro-hide", showVer);
    cls("o-heads", "on", showVer);
    const dk = (x) => showDraft && after(x);
    setTok("c-1", m("d", "1"), "slot" + (dk(2.8) ? " draft" : "") + (showVer && after(6.6) ? " ok" : ""));
    setTok("c-2", m("d", "2"), "slot" + (dk(2.9) ? " draft" : "") + (showVer && after(6.8) ? " ok" : ""));
    setTok("c-3", m("d", "3"), "slot" + (dk(3.0) ? " draft" : "") + (showVer && after(7.0) ? " ok" : ""));
    setTok("c-v", m("V", "4"), "slot" + (showVer && after(7.2) ? " ver" : "") + (showDraft ? " ro-hide" : ""));
    const rej = showVer && after(7.25);
    setTok("c-r1", m("d", "4"), "slot" + (dk(3.1) || rej ? " draft" : ""));
    setTok("c-r2", "…", "dots slot" + (dk(3.15) || rej ? " draft" : ""));
    setTok("c-r3", m("d", "16"), "slot" + (dk(3.2) || rej ? " draft" : ""));
    cls("c-rej", "on", rej);
    cls("c-brace", "on", after(T.commit));
    cls("c-lab", "on", after(T.commit));

    // input window: masks -> draft tokens -> (next round) masks; prefix and anchor update after the round
    const filled = after(4.5) && t < T.hold;
    setTok("in-m1", filled ? m("d", "1") : MASK, filled ? "draft" : "mask");
    setTok("in-m2", "…", filled ? "draft dots2" : "mask");
    setTok("in-m3", filled ? m("d", "16") : MASK, filled ? "draft" : "mask");
    $("in-mlab").textContent = filled ? "16 draft tokens" : "15 mask tokens";
    const nextRound = after(T.hold);
    setTok("in-1", nextRound ? m("d", "1") : m("x", "n−3"), nextRound ? "ctx new" : "ctx");
    setTok("in-2", nextRound ? m("d", "2") : m("x", "n−2"), nextRound ? "ctx new" : "ctx");
    setTok("in-3", nextRound ? m("d", "3") : m("x", "n−1"), nextRound ? "ctx new" : "ctx");
    setTok("in-a", nextRound ? m("V", "4") : m("x", "n"), "anchor");

    // movers along the return paths
    let mx = null;
    const fillU = (t - 3.5) / 1.0, backU = (t - (T.back + 0.1)) / 1.2;
    if (fillU >= 0 && fillU <= 1) mx = placeMover(fillPath, fillLen, fillU, "draft", `${m("d", "1")}<tspan> … </tspan>${m("d", "16")}`, 64);
    else if (backU >= 0 && backU <= 1) mx = placeMover(nextPath, nextLen, backU, "ver", m("V", "4"), 30);
    mover.style.display = mx == null ? "none" : "";
    cls("ro-fill", "flow", p === "fill");
    cls("ro-next", "flow", p === "back");
    $("ro-plab").textContent = p === "fill" ? "draft tokens go back in" : "next anchor";

    if (mx != null) follow(mx, false);
    else if (p !== lastFocus && FOCUS[p] != null) follow(FOCUS[p], playing);
    lastFocus = p;

    const key = p === "hold" ? "back" : p;
    if (key !== lastCap) { cap.innerHTML = CAP[key]; lastCap = key; }
  }

  // ---------- clock ----------
  let clock = 0, last = null, playing = true, visible = false;
  const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  function frame(ts) {
    const dt = last == null ? 0 : Math.min(0.1, (ts - last) / 1000);
    last = ts;
    if (playing && visible && !reduce) {
      clock = (clock + dt) % LOOP;
      render(clock);
    }
    requestAnimationFrame(frame);
  }
  if ("IntersectionObserver" in window) {
    new IntersectionObserver((es) => { visible = es[0].isIntersecting; }, { threshold: 0.2 }).observe(wrap);
  } else visible = true;
  pauseBtn.addEventListener("click", () => {
    playing = !playing;
    pauseBtn.textContent = playing ? "Pause" : "Play";
  });
  if (reduce) { clock = 6.0; pauseBtn.hidden = true; }
  render(clock);
  requestAnimationFrame(frame);

  // Jump to a moment (for screenshots): TriADRoles.seek(seconds).
  window.TriADRoles = { LOOP, T, seek(t) { playing = false; pauseBtn.textContent = "Play"; clock = t; render(t); } };
})();
