// Step-by-step walkthrough of one self-speculative round.
// Four columns: the frozen AR model, the context KV cache it writes, the draft path that reads it,
// and the verification result.
(function () {
  const $ = (id) => document.getElementById(id);
  if (!$("loop-demo")) return;

  const CTX = ["Mia", "buys", "4", "boxes", "of", "12", "pencils", ",", "so", "she"];
  const ANCHOR = "has";
  const DRAFT = ["4", "×", "12", "=", "48", "pencils", ",", "and", "she", "has", "48", "pencils", "to", "share", "with", "friends"];
  const ACCEPT = 6;          // d1..d6 match the verifier
  const VERIFIER = ".";      // verifier's own token at position 7
  // The AR model's greedy predictions at the 16 proposal positions. After the first mismatch they
  // are conditioned on a rejected token and are not used, so they are drawn as "–".
  const ARPRED = DRAFT.map((w, k) => (k < ACCEPT ? w : k === ACCEPT ? VERIFIER : "–"));
  const NEW = DRAFT.length + 1;  // anchor + 16 proposals enter the verification pass
  const KEEP = ACCEPT + 1;       // anchor + 6 accepted proposals stay in the cache
  const PAIRS = 8, FIRST = 20;
  const DRAFT_DT = 200;          // ms per draft layer in step 3
  const PREFILL_DT = 90;         // ms per AR layer in step 1 (already done, so it runs fast)
  const VERIFY_DT = 110;         // ms per AR layer in step 5
  const CMP_DT = 110;            // ms per compared position in step 5

  const STEPS = [
    { key: "Encode", title: "The AR model has encoded the prefix.", dim: ["col-draft", "col-verify"],
      cap: "With adapters off (g = 0), the frozen backbone has already run the committed prefix through all 36 layers. Each layer wrote its keys and values to the context KV cache (red arrows), the only persistent cache." },
    { key: "Window", title: "Build the window.", dim: ["col-ar", "col-draft", "col-verify"],
      cap: "The window holds the anchor xₙ, the last committed token, followed by 15 mask tokens. The KV cache holds every token before the anchor; the anchor is not cached yet, so it enters through the window." },
    { key: "Draft", title: "Run the shallow draft.", dim: ["col-ar", "col-verify"],
      cap: "Sixteen adapted layers run in their original order, as eight layer pairs. Each attention sublayer reads the context KV of its own AR layer (blue arrows); layers 0–19 are skipped, so KV 0–19 is never read. Layers 20, 22, …, 34 skip their FFN." },
    { key: "Propose", title: "16 proposals in one pass.", dim: ["col-ar", "col-verify"],
      cap: "A single forward pass of the draft predicts all 16 window positions at once." },
    { key: "Verify", title: "Verify in parallel.", dim: ["col-draft"],
      cap: "With adapters off (g = 0), the frozen model runs the anchor and the 16 proposals through all 36 layers in one parallel pass; each layer writes their keys and values (red arrows). Its own greedy predictions match the first six proposals; at the seventh it predicts “.” instead of “,”." },
    { key: "Commit", title: "Commit 6 + 1 tokens.", dim: ["col-ar", "col-draft"],
      cap: "TriAD keeps the matching prefix and appends one AR token from the verifier, so one round commits seven tokens. At every layer the cache keeps the new entries of the anchor and the six accepted tokens and drops the other ten." },
    { key: "Next", title: "The next round starts.", dim: ["col-ar", "col-draft", "col-verify"],
      cap: "That AR token becomes the next anchor; its keys and values are written by the next verification pass. Repeating this loop reproduces greedy AR decoding exactly, several tokens at a time." }
  ];

  // ---------- static structure ----------
  const stepsBox = $("loop-steps");
  STEPS.forEach((s, i) => {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = `${i + 1} ${s.key}`;
    b.addEventListener("click", () => { pause(); go(i, true); });
    stepsBox.appendChild(b);
  });

  // Full-width row (Embedding, LM head) in a model column.
  function ioRow(host, text, cls) {
    const r = document.createElement("div");
    r.className = "dl io" + (cls ? " " + cls : "");
    r.innerHTML = `<span class="idx"></span><span class="sub io-bar">${text}</span>`;
    host.appendChild(r);
    return r.children[1];
  }

  // Context KV. The rows line up with the layer rows of both model columns.
  const kvStack = $("kv-stack");
  const kvTop = document.createElement("div");
  kvTop.className = "kv-spacer";            // level with the Embedding rows
  kvStack.appendChild(kvTop);
  const kvLow = document.createElement("div");
  kvLow.className = "kv-low";
  kvLow.innerHTML = "<span>KV 0–19</span><small>not read by draft</small>";
  kvStack.appendChild(kvLow);
  // New cache entries written by the verification pass: one cell per window position (anchor + 16).
  const strips = [];
  function strip(host) {
    const s = document.createElement("span");
    s.className = "kv-new";
    for (let k = 0; k < NEW; k++) {
      const c = document.createElement("i");
      if (k < KEEP) c.className = "keep";
      s.appendChild(c);
    }
    host.appendChild(s);
    strips.push(s);
  }
  strip(kvLow);
  const kv = [], kvPairs = [];
  for (let p = 0; p < PAIRS; p++) {
    const g = document.createElement("div");
    g.className = "kv-pair";
    for (let j = 0; j < 2; j++) {
      const d = document.createElement("div");
      d.className = "kv";
      d.textContent = "KV " + (FIRST + 2 * p + j);
      strip(d);
      g.appendChild(d);
      kv.push(d);
    }
    kvStack.appendChild(g);
    kvPairs.push(g);
  }
  const kvRows = [kvLow, ...kv];
  const kvFoot = $("kv-foot");

  // Frozen AR model: all 36 layers run attention and FFN.
  const arStack = $("ar-stack");
  const arEmb = ioRow(arStack, "EMBEDDING", "ar");
  const arLow = document.createElement("div");
  arLow.className = "ar-low";
  arLow.textContent = "L0–19";
  arStack.appendChild(arLow);
  const arPairs = [], arLayers = [];
  for (let p = 0; p < PAIRS; p++) {
    const box = document.createElement("div");
    box.className = "pair ar";
    for (let j = 0; j < 2; j++) {
      const l = FIRST + 2 * p + j;
      const row = document.createElement("div");
      row.className = "dl ar";
      row.innerHTML = `<span class="idx">L${l}</span><span class="sub attn">ATTN</span><span class="sub mlp">FFN</span>`;
      box.appendChild(row);
      arLayers.push({ row, attn: row.children[1], mlp: row.children[2], kv: kv[2 * p + j] });
    }
    arStack.appendChild(box);
    arPairs.push(box);
  }
  const arHead = ioRow(arStack, "LM HEAD", "ar");
  const arSubs = [arEmb, arLow, arHead, ...arLayers.flatMap((L) => [L.attn, L.mlp])];

  // Draft path: layers 20-35 with adapters on; the first layer of each pair skips its FFN.
  const draftStack = $("draft-stack");
  const dEmb = ioRow(draftStack, "EMBEDDING", "");
  const skipBox = document.createElement("div");
  skipBox.className = "dl-skip";
  skipBox.textContent = "L0–19 · skipped";
  draftStack.appendChild(skipBox);
  const pairs = [];
  for (let p = 0; p < PAIRS; p++) {
    const box = document.createElement("div");
    box.className = "pair";
    const layers = [];
    for (let j = 0; j < 2; j++) {
      const l = FIRST + 2 * p + j;
      const row = document.createElement("div");
      row.className = "dl";
      row.innerHTML = `<span class="idx">L${l}</span><span class="sub attn">ATTN</span><span class="sub mlp">FFN</span>`;
      box.appendChild(row);
      layers.push({ row, attn: row.children[1], mlp: row.children[2], skip: j === 0, kv: kv[2 * p + j] });
    }
    draftStack.appendChild(box);
    pairs.push({ box, layers });
  }
  const dHead = ioRow(draftStack, "LM HEAD", "");

  // Arrows: AR layer -> its KV (red, dashed, "write") and KV -> draft layer (blue, "read").
  // They are drawn only while the columns sit side by side.
  const NS = "http://www.w3.org/2000/svg";
  const colsEl = document.querySelector("#loop-demo .loop-cols");
  const linkSvg = document.createElementNS(NS, "svg");
  linkSvg.setAttribute("class", "kv-links");
  linkSvg.setAttribute("aria-hidden", "true");
  linkSvg.innerHTML = '<defs>' +
    '<marker id="kv-arrow" viewBox="0 0 8 8" refX="7.5" refY="4" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L8,4 L0,8 z" class="kv-arrow-head"/></marker>' +
    '<marker id="kv-arrow-w" viewBox="0 0 8 8" refX="7.5" refY="4" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L8,4 L0,8 z" class="kv-arrow-head-w"/></marker>' +
    '</defs>';
  colsEl.appendChild(linkSvg);
  let links = [];   // { a, b, kind: "read" | "write", state: "on" | "done" }
  function lane(x, y, text) {
    const t = document.createElementNS(NS, "text");
    t.setAttribute("x", x);
    t.setAttribute("y", y);
    t.setAttribute("class", "lane-lab");
    t.textContent = text;
    linkSvg.appendChild(t);
  }
  function drawLinks() {
    linkSvg.querySelectorAll(".kv-link, .lane-lab").forEach((p) => p.remove());
    const base = colsEl.getBoundingClientRect();
    linkSvg.setAttribute("width", base.width);
    linkSvg.setAttribute("height", base.height);
    const ar = $("col-ar").getBoundingClientRect(), kc = $("col-kv").getBoundingClientRect(), dc = $("col-draft").getBoundingClientRect();
    const y0 = kvStack.getBoundingClientRect().top - base.top - 3;
    if (ar.width && ar.right < kc.left) lane((ar.right + kc.left) / 2 - base.left, y0, "write");
    if (kc.right < dc.left) lane((kc.right + dc.left) / 2 - base.left, y0, "read");
    links.forEach(({ a: ea, b: eb, kind, state }) => {
      const a = ea.getBoundingClientRect(), b = eb.getBoundingClientRect();
      if (!a.width || !b.width || a.right > b.left - 4) return; // hidden or stacked
      const x1 = a.right - base.left + 1, y1 = a.top + a.height / 2 - base.top;
      const x2 = b.left - base.left - 2, y2 = b.top + b.height / 2 - base.top;
      const p = document.createElementNS(NS, "path");
      p.setAttribute("d", `M${x1},${y1} C${(x1 + x2) / 2},${y1} ${(x1 + x2) / 2},${y2} ${x2},${y2}`);
      p.setAttribute("class", `kv-link ${kind} ${state}`);
      p.setAttribute("marker-end", `url(#${kind === "write" ? "kv-arrow-w" : "kv-arrow"})`);
      linkSvg.appendChild(p);
    });
  }
  function addLink(a, b, kind) {
    links.forEach((x) => { if (x.kind === kind) x.state = "done"; });
    links.push({ a, b, kind, state: "on" });
    drawLinks();
  }
  function settleLinks() { links.forEach((x) => { x.state = "done"; }); drawLinks(); }
  window.addEventListener("resize", drawLinks);
  if ("ResizeObserver" in window) new ResizeObserver(drawLinks).observe(colsEl);

  // Verification cells: the draft proposal on top, the AR model's own prediction below.
  const vrows = $("verify-rows");
  const vcells = DRAFT.map(() => {
    const c = document.createElement("div");
    c.className = "vcell";
    c.innerHTML = '<span class="vd"></span><span class="va"></span>';
    vrows.appendChild(c);
    return { c, d: c.children[0], a: c.children[1] };
  });

  function tok(text, cls) {
    const s = document.createElement("span");
    s.className = "tok " + cls;
    s.textContent = text;
    return s;
  }
  function label(t) { const s = document.createElement("span"); s.className = "lbl"; s.textContent = t; return s; }
  let propEls = [];
  const verdict = (k) => (k < ACCEPT ? "ok" : k === ACCEPT ? "miss" : "bad");
  const verdictCell = (k) => (k < ACCEPT ? "ok" : k === ACCEPT ? "bad" : "skip");

  // ---------- rendering ----------
  let timers = [];
  function later(fn, ms) { timers.push(setTimeout(fn, ms)); }
  function clear() { timers.forEach(clearTimeout); timers = []; }

  function resetDraft(lit) {
    [dEmb, dHead].forEach((s) => s.classList.toggle("lit", lit));
    pairs.forEach(({ box, layers }) => {
      box.classList.remove("live");
      layers.forEach((L) => {
        L.attn.classList.toggle("lit", lit);
        L.mlp.className = "sub mlp" + (L.skip ? " skip" : lit ? " lit" : "");
      });
    });
    kv.forEach((k) => k.classList.remove("read", "was-read"));
    kvPairs.forEach((g) => g.classList.remove("live"));
  }

  function resetAR(lit) {
    arSubs.forEach((s) => { s.classList.toggle("lit", lit); s.classList.remove("cur"); });
    arPairs.forEach((b) => b.classList.remove("live"));
    $("col-ar").classList.remove("run");
  }

  // One pass of the frozen model, layer by layer. Each layer writes its KV entry.
  // fill: the prefill pass fills the cache; strip: the verification pass writes the window's entries.
  function arSweep(lowMs, dt, { fill, strip: writeStrip }) {
    const cur = (els) => { arSubs.forEach((s) => s.classList.remove("cur")); els.forEach((s) => s.classList.add("cur")); };
    const runKV = (r) => { kvRows.forEach((x) => x.classList.remove("run")); if (r) r.classList.add("run"); };
    $("col-ar").classList.add("run");
    later(() => { arEmb.classList.add("lit"); cur([arEmb]); }, 0);
    later(() => {
      arLow.classList.add("lit"); cur([arLow]); runKV(kvLow);
      if (fill) kvLow.classList.add("fill");
      if (writeStrip) strips[0].classList.add("w");
      addLink(arLow, kvLow, "write");
    }, 150);
    arLayers.forEach((L, j) => later(() => {
      arPairs.forEach((b, q) => b.classList.toggle("live", q === (j >> 1)));
      L.attn.classList.add("lit"); L.mlp.classList.add("lit"); cur([L.attn, L.mlp]);
      runKV(L.kv);
      if (fill) L.kv.classList.add("fill");
      if (writeStrip) strips[j + 1].classList.add("w");
      addLink(L.row, L.kv, "write");
    }, 150 + lowMs + j * dt));
    const end = 150 + lowMs + arLayers.length * dt;
    later(() => {
      runKV(null);
      arPairs.forEach((b) => b.classList.remove("live"));
      arHead.classList.add("lit"); cur([arHead]);
      settleLinks();
    }, end);
    later(() => { cur([]); $("col-ar").classList.remove("run"); }, end + 350);
    return end;
  }

  function tokens(step) {
    const box = $("loop-tokens");
    box.innerHTML = "";
    // Row 1: committed text. Grey outline = in the AR KV cache, red outline = anchor (not cached).
    // At Commit the accepted proposals show green and the verifier token solid red, as in the hero race.
    const r1 = document.createElement("div");
    r1.className = "trow";
    r1.appendChild(label("COMMITTED"));
    CTX.forEach((w) => r1.appendChild(tok(w, "ctx")));
    if (step < 5) r1.appendChild(tok(ANCHOR, "anchor"));
    else {
      r1.appendChild(tok(ANCHOR, "ctx"));
      DRAFT.slice(0, ACCEPT).forEach((w) => r1.appendChild(tok(w, step === 5 ? "acc in" : "ctx")));
      r1.appendChild(tok(VERIFIER, step === 5 ? "ver in" : "anchor"));
    }
    box.appendChild(r1);
    if (step === 0 || step === 5) return;

    // Row 2: the window (anchor + 15 masks) or the 16 proposals.
    const r2 = document.createElement("div");
    r2.className = "trow";
    propEls = [];
    if (step === 3 || step === 4) {
      r2.appendChild(label("PROPOSALS"));
      DRAFT.forEach((w) => {
        const t = tok(w, step === 3 ? "draft in" : "draft");
        propEls.push(t);
        r2.appendChild(t);
      });
    } else {
      r2.appendChild(label("WINDOW"));
      r2.appendChild(tok(step === 6 ? VERIFIER : ANCHOR, "anchor"));
      for (let k = 0; k < 15; k++) r2.appendChild(tok("[M]", "mask in"));
    }
    box.appendChild(r2);
  }

  function go(i, animate) {
    clear();
    cur = i;
    const S = STEPS[i];
    [...stepsBox.children].forEach((b, k) => { b.classList.toggle("is-on", k === i); b.classList.toggle("done", k < i); });
    $("loop-title").textContent = S.title;
    $("loop-sub").textContent = `Step ${i + 1} of ${STEPS.length}`;
    $("loop-caption").textContent = S.cap;
    ["col-ar", "col-kv", "col-draft", "col-verify"].forEach((c) => $(c).classList.toggle("dim", S.dim.includes(c)));

    tokens(i);
    links = [];
    resetDraft(i >= 3);
    resetAR(i === 5 || (i === 0 && !animate));
    kvRows.forEach((r) => r.classList.remove("run"));
    strips.forEach((s) => { s.className = "kv-new" + (i === 5 ? " c" : i === 6 ? " n" : ""); });

    // Step 1: the prefill pass (already done) fills the cache layer by layer.
    kvRows.forEach((r) => r.classList.add("fill"));
    let hold = 2700;
    if (i === 0) {
      if (animate) {
        kvRows.forEach((r) => r.classList.remove("fill"));
        hold = arSweep(250, PREFILL_DT, { fill: true }) + 1500;
      } else {
        links = [{ a: arLow, b: kvLow, kind: "write", state: "done" }]
          .concat(arLayers.map((L) => ({ a: L.row, b: L.kv, kind: "write", state: "done" })));
      }
    }

    // Step 3: the draft path, layer by layer; each attention sublayer reads its own layer's KV.
    if (i === 2) {
      const order = [];
      pairs.forEach((P) => P.layers.forEach((L) => order.push({ P, L })));
      const dt = animate ? DRAFT_DT : 0;
      dEmb.classList.add("lit");
      order.forEach(({ P, L }, j) => {
        later(() => {
          pairs.forEach((Q, q) => { Q.box.classList.toggle("live", Q === P); kvPairs[q].classList.toggle("live", Q === P); });
          kv.forEach((k) => k.classList.remove("read"));
          L.kv.classList.add("read", "was-read");
          addLink(L.kv, L.row, "read");
          L.attn.classList.add("lit");
          if (!L.skip) later(() => L.mlp.classList.add("lit"), dt * 0.5);
        }, j * dt);
      });
      later(() => {
        pairs.forEach((Q) => Q.box.classList.remove("live"));
        kvPairs.forEach((g) => g.classList.remove("live"));
        kv.forEach((k) => k.classList.remove("read"));
        dHead.classList.add("lit");
        settleLinks();
      }, order.length * dt + 250);
      hold = order.length * DRAFT_DT + 2600;
    }

    // Step 5: the verification pass writes the window's KV, then its predictions meet the proposals.
    $("verify-box").classList.toggle("live", i === 4 || i === 5);
    vcells.forEach(({ c, d, a }, k) => {
      d.textContent = i >= 3 ? DRAFT[k] : "d" + (k + 1);
      a.textContent = i >= 5 ? ARPRED[k] : "";
      c.className = "vcell" + (i < 3 ? " ph" : "") + (i >= 5 ? " " + verdictCell(k) : "");
    });
    if (i === 4) {
      const tAR = arSweep(750, VERIFY_DT, { strip: true }) + 200;   // predictions leave the LM head
      const tCmp = tAR + 450;
      later(() => vcells.forEach(({ a }, k) => { a.textContent = ARPRED[k]; a.classList.remove("in"); void a.offsetWidth; a.classList.add("in"); }), tAR);
      vcells.forEach(({ c }, k) => later(() => {
        c.classList.add(verdictCell(k));
        if (propEls[k]) propEls[k].className = "tok " + verdict(k);
      }, tCmp + k * CMP_DT));
      hold = tCmp + DRAFT.length * CMP_DT + 2000;
    }
    if (i === 5) hold = 3800;
    if (kvFoot) kvFoot.textContent =
      i === 4 ? "verify pass · writes KV for anchor + 16 proposals" :
      i === 5 ? `keeps ${KEEP} new positions · drops ${NEW - KEEP}` :
      i === 6 ? `persistent context KV · +${KEEP} positions` : "persistent context KV";

    // Commit
    $("commit-box").classList.toggle("live", i === 5);
    $("commit-n").textContent = i >= 5 ? `${ACCEPT} + 1` : "–";

    drawLinks();
    if (playing) {
      later(() => {
        if (cur < STEPS.length - 1) go(cur + 1, true);
        else { pause(); }
      }, hold);
    }
  }

  // ---------- controls ----------
  let cur = 0, playing = false;
  const playBtn = $("loop-play");
  function play() {
    playing = true;
    playBtn.textContent = "Pause";
    if (cur >= STEPS.length - 1) go(0, true); else go(cur, true);
  }
  function pause() {
    playing = false;
    playBtn.textContent = "Play";
    clear();
  }
  playBtn.addEventListener("click", () => (playing ? pause() : play()));
  $("loop-replay").addEventListener("click", () => { playing = true; playBtn.textContent = "Pause"; go(0, true); });

  // Start playing the first time the demo scrolls into view.
  let started = false;
  if ("IntersectionObserver" in window) {
    new IntersectionObserver((es) => {
      if (es[0].isIntersecting && !started) { started = true; play(); }
    }, { threshold: 0.15 }).observe($("loop-demo"));
  }
  go(0, false);
})();
