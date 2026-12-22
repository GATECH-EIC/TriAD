// Hero, above the decoding replay: the TriAD method, animated after panel (b) of the paper's architecture figure and
// in the style of the AR decoding animation (js/ar.js). Three columns: the frozen AR backbone
// (red), the context KV cache (grey) and the shallow draft path (green panel, blue layers).
//   Prefill: the AR backbone runs the prompt layer by layer and writes the KV cache.
//   Round:   the AR token becomes the anchor; the draft path (g = 1) skips layers 0-19 and runs
//            layers 20-35 in pairs, the first layer of each pair attention-only, every attention
//            reading the AR KV cache of its own layer, and proposes 16 tokens. The anchor and the
//            proposals go to the AR backbone (g = 0), which checks them in one pass, keeps the
//            longest matching prefix plus one AR token, and that token becomes the next anchor.
// Every pass draws its boxes one by one. The draft path clears when the verification pass starts, and the
// AR backbone clears before the next round, while the KV cache stays. URL option: ?t=SECONDS
// shows a paused frame.
(function () {
  const wrap = document.getElementById("tr-svg");
  if (!wrap) return;
  const NS = "http://www.w3.org/2000/svg";
  const REDUCED = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const demo = document.getElementById("tr-demo");
  const scroller = wrap.parentNode;                  // scrolls sideways on phones
  const overflowing = () => {                        // shows the scroll hint when it does
    const over = scroller.scrollWidth > scroller.clientWidth + 2;
    if (demo._over !== over) { demo._over = over; demo.classList.toggle("tr-over", over); }
    return over;
  };

  const N = 36, WIN = 16, NV = WIN + 1, NPROMPT = 5; // NV: the anchor and 16 proposals go to the verifier
  const COMMITS = [7, 9];                            // example acceptance: k - 1 proposals + 1 AR token

  // ---------- geometry (SVG units) ----------
  const VW = 724, VH = 600;
  const CW = 10.6, CH = 12, PITCH = 12.6;            // token chips
  const IN_Y = 34, OUT_Y = 552;                      // input and output rows
  const TY = 7, BY = 590, RX = 708;                  // travel lanes: top, bottom, right
  const PY = 58, PB = 538;                           // panels: top and bottom
  const SH = 14, PAD = 3, SG = 2, LH = PAD + SH + SG + SH + PAD;
  const A = { px: 10, pw: 240, bx: 20, bw: 220, lbl: 64 };
  const K = { px: 290, pw: 100, bx: 300, bw: 80 };
  const D = { px: 430, pw: 262, bx: 444, bw: 234, lbl: 60 };
  [A, D].forEach((c) => { c.cx = c.bx + c.bw / 2; c.sx = c.bx + c.lbl + 4; c.sw = c.bw - c.lbl - 8; c.fx = c.bx + 16; });
  K.cx = K.bx + K.bw / 2;
  const rowW = (n) => n * PITCH - (PITCH - CW);
  const AX0 = A.cx - rowW(NV) / 2;
  const DX0 = D.cx - rowW(WIN) / 2;
  const PX0 = A.cx - rowW(NPROMPT) / 2;
  const slotA = (j) => AX0 + j * PITCH + CW / 2;     // centre of AR input slot j (0 = anchor)
  const slotD = (j) => DX0 + j * PITCH + CW / 2;     // centre of draft slot j

  // Rows shared by all three columns, aligned as in the figure
  const GEO = {
    emb: { y: 98, h: 20 }, l0: { y: 126, h: LH }, g1: { y: 170, h: 22 },
    l20: { y: 202, h: LH }, l21: { y: 244, h: LH }, g2: { y: 290, h: 22 },
    l32: { y: 322, h: LH }, l33: { y: 364, h: LH }, l34: { y: 418, h: LH }, l35: { y: 460, h: LH },
    head: { y: 510, h: 20 }
  };
  const PAIRS = [[20, 21, 197, 285], [32, 33, 317, 405], [34, 35, 413, 501]];   // draft pair frames: y0, y1
  const mid = (g) => g.y + g.h / 2;

  // ---------- passes: sublayers in order, with the seconds each takes ----------
  // Drawn layers are slowed down to be readable; folded layers go faster. The MLP takes longer
  // than attention, as it holds most of a layer's weights. Not to scale.
  const T_ATT = 0.16, T_MLP = 0.36, T_END = 0.35, F_ATT = 0.015, F_MLP = 0.055;
  // AR backbone: embedding, 36 layers (attention, then MLP), norm and LM head
  const AROWS = [
    { kind: "emb", ...GEO.emb, text: "Embedding" },
    { kind: "layer", l: 0, ...GEO.l0 },
    { kind: "gap", first: 1, last: 19, ...GEO.g1 },
    { kind: "layer", l: 20, ...GEO.l20 }, { kind: "layer", l: 21, ...GEO.l21 },
    { kind: "gap", first: 22, last: 31, ...GEO.g2 },
    { kind: "layer", l: 32, ...GEO.l32 }, { kind: "layer", l: 33, ...GEO.l33 },
    { kind: "layer", l: 34, ...GEO.l34 }, { kind: "layer", l: 35, ...GEO.l35 },
    { kind: "head", ...GEO.head, text: "Norm / LM Head" }
  ];
  const aRow = (l) => AROWS.find((r) => (r.kind === "layer" && r.l === l) || (r.kind === "gap" && l >= r.first && l <= r.last));
  const SA = [{ kind: "emb", row: AROWS[0], bd: T_END }];
  for (let l = 0; l < N; l++) {
    const row = aRow(l), gap = row.kind === "gap";
    SA.push({ kind: "att", l, row, gap, bd: gap ? F_ATT : T_ATT });
    SA.push({ kind: "mlp", l, row, gap, bd: gap ? F_MLP : T_MLP });
  }
  SA.push({ kind: "head", row: AROWS[AROWS.length - 1], bd: T_END });

  // Draft path: embedding, skip layers 0-19, 8 pairs (20, 21) ... (34, 35), norm and LM head.
  // In each pair the first layer runs attention only; the second runs attention and MLP.
  const DROWS = [
    { kind: "emb", ...GEO.emb, text: "Embedding" },
    { kind: "skip", y: GEO.emb.y + GEO.emb.h, h: PAIRS[0][2] - GEO.emb.y - GEO.emb.h },
    { kind: "layer", l: 20, first: true, ...GEO.l20 }, { kind: "layer", l: 21, ...GEO.l21 },
    { kind: "gap", first: 22, last: 31, ...GEO.g2 },
    { kind: "layer", l: 32, first: true, ...GEO.l32 }, { kind: "layer", l: 33, ...GEO.l33 },
    { kind: "layer", l: 34, first: true, ...GEO.l34 }, { kind: "layer", l: 35, ...GEO.l35 },
    { kind: "head", ...GEO.head, text: "Norm / LM Head" }
  ];
  const dRow = (l) => DROWS.find((r) => (r.kind === "layer" && r.l === l) || (r.kind === "gap" && l >= r.first && l <= r.last));
  const SD = [{ kind: "emb", row: DROWS[0], bd: T_END }, { kind: "skip", row: DROWS[1], bd: 0.45 }];
  for (let la = 20; la < N; la += 2) {
    const ra = dRow(la), rb = dRow(la + 1), gap = ra.kind === "gap";
    SD.push({ kind: "att", l: la, row: ra, gap, bd: gap ? F_ATT : T_ATT });
    SD.push({ kind: "att", l: la + 1, row: rb, gap, bd: gap ? F_ATT : T_ATT });
    SD.push({ kind: "mlp", l: la + 1, row: rb, gap, bd: gap ? F_MLP : T_MLP });
  }
  SD.push({ kind: "head", row: DROWS[DROWS.length - 1], bd: T_END });

  const timeSubs = (subs, rows) => {
    let acc = 0;
    subs.forEach((x) => { x.b0 = acc; acc += x.bd; x.b1 = acc; });
    rows.forEach((r) => {
      const mine = subs.filter((x) => x.row === r);
      r.b0 = mine[0].b0; r.b1 = mine[mine.length - 1].b1;
    });
    return acc;
  };
  const A_T = timeSubs(SA, AROWS), D_T = timeSubs(SD, DROWS);

  // KV cache entries: layers 0-19 (written, never read by the draft), 20, 21, 22-31, 32-35
  const KVS = [
    { key: "0-19", sub: "0–19", y: GEO.l0.y + 4, h: GEO.g1.y + GEO.g1.h - 4 - (GEO.l0.y + 4), dim: true },
    { key: "20", sub: "20", y: mid(GEO.l20) - 10, h: 20 }, { key: "21", sub: "21", y: mid(GEO.l21) - 10, h: 20 },
    { key: "22-31", dots: true, y: GEO.g2.y, h: GEO.g2.h },
    { key: "32", sub: "32", y: mid(GEO.l32) - 10, h: 20 }, { key: "33", sub: "33", y: mid(GEO.l33) - 10, h: 20 },
    { key: "34", sub: "34", y: mid(GEO.l34) - 10, h: 20 }, { key: "35", sub: "35", y: mid(GEO.l35) - 10, h: 20 }
  ];
  const kvOf = (l) => KVS.find((k) => k.key === (l <= 19 ? "0-19" : l >= 22 && l <= 31 ? "22-31" : String(l)));
  // When the prefill pass writes each entry
  KVS.forEach((k) => { k.tw = Math.min(...SA.filter((x) => x.kind === "att" && kvOf(x.l) === k).map((x) => x.b0)); });

  // ---------- travel paths ----------
  const H2 = CH / 2;
  const plen = (pts) => pts.slice(1).reduce((s, q, i) => s + Math.hypot(q[0] - pts[i][0], q[1] - pts[i][1]), 0);
  // The AR token goes from the AR output, along the bottom and right lanes, to the draft window
  const glidePath = (sx) => [[sx, OUT_Y + H2], [sx, BY], [RX, BY], [RX, TY + H2], [slotD(0), TY + H2], [slotD(0), IN_Y + H2]];
  // Proposal i goes from the draft output, up the right lane and along the top, to AR input slot i + 1.
  // All chips share one eased clock and move at one speed, so the train never folds onto itself.
  const TRAIN = Array.from({ length: WIN }, (_, i) => {
    const pts = [[slotD(i), OUT_Y + H2], [RX, OUT_Y + H2], [RX, TY + H2], [slotA(i + 1), TY + H2], [slotA(i + 1), IN_Y + H2]];
    return { pts, len: plen(pts) };
  });
  // The anchor goes from the draft window, along the top, to AR input slot 0
  const ANC = { pts: [[slotD(0), IN_Y + H2], [slotD(0), TY + H2], [slotA(0), TY + H2], [slotA(0), IN_Y + H2]] };
  ANC.len = plen(ANC.pts);
  const T_TRAIN = 1.55, DEP = 0.03;                  // proposal 15 leaves first, proposal 0 last
  const TRAIN_V = TRAIN[0].len / (T_TRAIN - (WIN - 1) * DEP);

  // ---------- timeline ----------
  const SEG = [];
  let tt = 0;
  const add = (name, dur, r) => { SEG.push({ name, r, t0: tt, t1: tt + dur }); tt += dur; };
  const FADE_IN = 0.35;
  add("intro", 1.5, -1);
  add("prefill", A_T, -1);
  add("pout", 0.7, -1);
  add("phold", 0.6, -1);
  COMMITS.forEach((k, r) => {
    add("anchor", 1.5, r);
    add("masks", 0.7, r);
    add("draft", D_T, r);
    add("dout", 0.7, r);
    add("dhold", 0.5, r);
    add("send", 1.7, r);
    add("verify", A_T, r);
    add("vout", 0.8, r);
    add("vhold", 2.2, r);
  });
  add("end", 2.8, COMMITS.length - 1);
  add("reset", 0.8, COMMITS.length - 1);
  const LOOP = tt;
  const STILL = SEG.find((x) => x.name === "end").t0 + 1;
  const TOTAL = COMMITS.reduce((a, b) => a + b, 0);

  const CAP = {
    intro: "TriAD keeps the frozen AR model. Its diffusion draft path runs 16 of the same 36 layers with LoRA adapters switched on and reads the AR model’s KV cache. Decoding starts from the prompt.",
    prefill: "The AR backbone runs the prompt through all 36 layers. Each attention sublayer writes its keys and values to the context KV cache.",
    pout: "The AR model outputs the first token.",
    anchor0: "That AR token becomes the anchor of the draft window.",
    anchor: "The AR token becomes the next anchor, and a new round begins.",
    masks: "The draft window is the anchor followed by 15 masks.",
    skip: "The draft path is the same backbone with its adapters switched on (g = 1). It skips layers 0–19.",
    pairs: "Layers 20–35 run in 8 pairs. The first layer of each pair runs attention only, and every attention sublayer reads the AR model’s KV cache at its own layer.",
    dout: "One short diffusion pass, reading 27% of the attention and FFN weights, proposes all 16 tokens.",
    send: "The anchor and the 16 proposals go to the AR backbone for verification.",
    verify: "With the adapters off (g = 0), the frozen AR model checks all 16 proposals against its own predictions in one pass through the 36 layers and writes their keys and values to the KV cache.",
    vout: (k) => `The first ${k - 1} proposals match the AR model’s own predictions. They are kept with one AR token: ${k} new tokens. The cache entries of the discarded proposals are dropped.`,
    end: `Each round costs one short draft pass and one verification pass. Two rounds committed ${TOTAL} tokens, and with greedy decoding the output matches AR decoding.`
  };
  const CAPS = [CAP.intro, CAP.prefill, CAP.pout, CAP.anchor0, CAP.anchor, CAP.masks, CAP.skip, CAP.pairs, CAP.dout, CAP.send, CAP.verify, CAP.end].concat(COMMITS.map(CAP.vout));

  // ---------- SVG helpers ----------
  const el = (tag, attrs, parent) => {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  };
  const text = (parent, x, y, s, cls) => { const t = el("text", { x, y, class: cls }, parent); t.textContent = s; return t; };
  const pathD = (pts) => "M" + pts.map((q) => q[0].toFixed(1) + "," + q[1].toFixed(1)).join(" L");

  const svg = el("svg", { viewBox: `0 0 ${VW} ${VH}`, role: "img",
    "aria-label": "The TriAD method, based on panel (b) of the paper's architecture figure. Left, the frozen AR backbone of 36 layers; middle, the context KV cache it writes; right, the shallow diffusion draft path, which is the same backbone with LoRA adapters switched on. The AR backbone first runs the prompt and writes the KV cache, and its first token becomes the anchor. The draft path skips layers 0 to 19 and runs layers 20 to 35 in 8 pairs; the first layer of each pair runs attention only, and every attention sublayer reads the AR KV cache of its own layer. One draft pass turns the anchor and 15 masks into 16 proposals. The anchor and the proposals go to the frozen AR backbone, which checks all 16 in one pass, keeps the longest matching prefix plus one AR token, and that token becomes the next anchor." });
  const defs = el("defs", {}, svg);
  // Arrowheads keep one size whatever the line width
  [["tr-arrow-ar", "ah ah-ar"], ["tr-arrow-dr", "ah ah-dr"]].forEach(([id, cls]) => {
    const m = el("marker", { id, viewBox: "0 0 8 8", refX: 7, refY: 4, markerWidth: 6.3, markerHeight: 6.3, markerUnits: "userSpaceOnUse", orient: "auto" }, defs);
    el("path", { d: "M0,0 L8,4 L0,8 z", class: cls }, m);
  });
  const fig = el("g", { class: "t-fig" }, svg);

  // ---------- panels ----------
  el("rect", { x: A.px, y: PY, width: A.pw, height: PB - PY, rx: 9, class: "pn pn-ar" }, fig);
  el("rect", { x: K.px, y: PY, width: K.pw, height: PB - PY, rx: 9, class: "pn pn-kv" }, fig);
  el("rect", { x: D.px, y: PY, width: D.pw, height: PB - PY, rx: 9, class: "pn pn-dr" }, fig);
  text(fig, A.cx, PY + 18, "AR backbone", "ttl");
  text(fig, A.cx, PY + 32, "36 serial layers · causal", "sub");
  text(fig, K.cx, PY + 18, "Context KV", "ttl");
  text(fig, D.cx, PY + 18, "Draft path", "ttl");
  text(fig, D.cx, PY + 32, "16 layers · 8 stages", "sub");
  text(fig, (A.px + A.pw + K.px) / 2, PY + 52, "write", "lane-lab");
  text(fig, (K.px + K.pw + D.px) / 2, PY + 52, "read", "lane-lab");
  text(fig, K.cx, OUT_Y + 9, "shared backbone", "kv-note");
  text(fig, K.cx, OUT_Y + 20, "and KV cache", "kv-note");

  // ---------- KV cache ----------
  const kvLayer = el("g", {}, fig);
  KVS.forEach((k) => {
    k.g = el("g", { class: "kv hid" }, kvLayer);
    if (k.dots) {
      // Folded layers 22-31: a dashed frame lights up around the dots while they are written or read
      el("rect", { x: K.bx + 6, y: k.y, width: K.bw - 12, height: k.h, rx: 3, class: "kv-frame" }, k.g);
      [-6, 0, 6].forEach((o) => el("circle", { cx: K.cx, cy: k.y + k.h / 2 + o, r: 1.7 }, k.g));
      return;
    }
    el("rect", { x: K.bx + 6, y: k.y, width: K.bw - 12, height: k.h, rx: 3, class: k.dim ? "kv-box dim" : "kv-box" }, k.g);
    const t = el("text", { x: K.cx, y: k.y + k.h / 2 + 3, class: "kv-t" }, k.g);
    el("tspan", {}, t).textContent = "KV";
    const s = el("tspan", { dy: 3, class: "kv-s" }, t);
    s.textContent = k.sub;
  });

  // ---------- one model column ----------
  function buildColumn(C, rows, cls, lora) {
    const g = el("g", { class: "col " + cls }, fig);
    const mk = cls === "col-ar" ? "url(#tr-arrow-ar)" : "url(#tr-arrow-dr)";
    const line = (x1, y1, x2, y2, c) => el("line", { x1, y1, x2, y2, class: c || "cn", "marker-end": mk }, g);
    const tag = (parent, x, y, h) => {   // a green "LoRA" badge at the right end of a box
      const t = el("g", { class: "lora" }, parent);
      el("rect", { x: x - 25, y: y + (h - 10) / 2, width: 22, height: 10, rx: 2 }, t);
      text(t, x - 14, y + h / 2 + 2.6, "LoRA", "");
      return t;
    };
    const box = (parent, x, y, w, h, label, c, withLora) => {
      const b = el("g", { class: c }, parent);
      el("rect", { x, y, width: w, height: h, rx: 4 }, b);
      text(b, x + (withLora ? (w - 24) / 2 : w / 2), y + h / 2 + 3.5, label, "");
      if (withLora) tag(b, x + w, y, h);
      return b;
    };
    C.g = g; C.rows = rows; C.mk = mk;
    // Pair frames (draft only), drawn under the rows
    if (cls === "col-dr") {
      C.frames = PAIRS.map(([la, lb, y0, y1]) => ({
        la, el: el("rect", { x: C.bx - 7, y: y0, width: C.bw + 14, height: y1 - y0, rx: 7, class: "pair hid" }, g)
      }));
    }
    rows.forEach((r) => {
      if (r.kind === "emb" || r.kind === "head") { r.g = box(g, C.bx, r.y, C.bw, r.h, r.text, "bx solo", lora); return; }
      if (r.kind === "skip") {
        r.g = el("g", { class: "skipg hid" }, g);
        r.line = el("line", { x1: C.cx, y1: r.y + 0.5, x2: C.cx, y2: r.y + 0.5, class: "cn on-skip" }, r.g);
        r.y2 = r.y + r.h - 1.5;
        text(r.g, C.cx - 10, r.y + r.h / 2 + 4, "Skip layers 0–19", "skip-lab");
        return;
      }
      if (r.kind === "gap") {
        r.g = el("g", { class: "gp" }, g);
        el("rect", { x: C.bx, y: r.y, width: C.bw, height: r.h, rx: 6, class: "gframe" }, r.g);
        el("line", { x1: C.cx, y1: r.y + 2, x2: C.cx, y2: r.y + r.h - 2, class: "dots" }, r.g);
        text(r.g, C.cx - 10, r.y + r.h / 2 + 3.5, `Layers ${r.first}–${r.last}`, "gl");
        const bx = C.cx + 12, bw = C.bx + C.bw - 10 - bx;
        el("rect", { x: bx, y: r.y + r.h / 2 - 3, width: bw, height: 6, rx: 3, class: "track" }, r.g);
        r.bar = el("rect", { x: bx, y: r.y + r.h / 2 - 3, width: 0, height: 6, rx: 3, class: "bar" }, r.g);
        r.barW = bw;
        return;
      }
      r.g = el("g", { class: "ly" }, g);
      el("rect", { x: C.bx, y: r.y, width: C.bw, height: r.h, rx: 6, class: "frame" }, r.g);
      text(r.g, C.bx + C.lbl / 2 + 2, r.y + r.h / 2 + 3.7, `Layer ${r.l}`, "ll");
      r.att = box(r.g, C.sx, r.y + PAD, C.sw, SH, "Attention", "bx", lora);
      r.mlp = box(r.g, C.sx, r.y + PAD + SH + SG, C.sw, SH, "FFN", r.first ? "bx skipped" : "bx", lora);
    });
    // Connectors into each row, centred as in the figure
    rows.forEach((r, i) => {
      if (!i || r.kind === "skip") return;
      const p = rows[i - 1];
      let y1 = p.y + p.h + 0.5, y2 = r.y - 1.5;
      if (cls === "col-dr") {
        // Between pairs the connector runs frame to frame
        const fp = PAIRS.find(([la, lb]) => p.kind === "layer" && p.l === lb);
        const fr = PAIRS.find(([la]) => r.kind === "layer" && r.l === la);
        if (p.kind === "skip") return;
        if (fp) y1 = fp[3] + 0.5;
        if (fr) y2 = fr[2] - 1.5;
      }
      r.arrow = line(C.cx, y1, C.cx, y2);
    });
    const head = rows[rows.length - 1];
    C.outArrow = line(C.cx, head.y + head.h + 0.5, C.cx, OUT_Y - 2);
    C.feed = el("path", { class: "feed hid" }, g);
    C.inArrow = el("path", { class: "cn hid", "marker-end": mk }, g);
  }
  const AC = Object.assign({}, A), DC = Object.assign({}, D);
  // Write and read arrows sit under the columns
  const wires = el("g", {}, fig);
  buildColumn(AC, AROWS, "col-ar", false);
  buildColumn(DC, DROWS, "col-dr", true);
  // Write: each AR row to its KV entry. Read: each KV entry the draft uses to its draft row.
  const WRITES = AROWS.filter((r) => r.kind === "layer" || r.kind === "gap").map((r) => {
    const kv = kvOf(r.kind === "layer" ? r.l : r.first), y = mid(r);
    return { row: r, kv, el: el("line", { x1: A.bx + A.bw, y1: y, x2: kv.dots ? K.cx - 9 : K.bx + 6, y2: y, class: "wire w hid" }, wires) };
  });
  const READS = DROWS.filter((r) => r.kind === "layer" || r.kind === "gap").map((r) => {
    const kv = kvOf(r.kind === "layer" ? r.l : r.first), y = mid(r);
    return { row: r, kv, el: el("line", { x1: kv.dots ? K.cx + 9 : K.bx + K.bw - 6, y1: y, x2: D.bx, y2: y, class: "wire r hid" }, wires) };
  });
  fig.insertBefore(wires, AC.g);

  // ---------- tokens ----------
  const tokLayer = el("g", {}, fig);
  const routeA = el("path", { class: "route ra hid", "marker-end": "url(#tr-arrow-ar)" }, tokLayer);
  const routeB = el("path", { class: "route rb hid" }, tokLayer);
  routeB.setAttribute("d", pathD([[DX0 + rowW(WIN) + 2, OUT_Y + H2], [RX, OUT_Y + H2], [RX, TY + H2], [slotA(0), TY + H2]]));
  const chip = (x, y) => {
    const g = el("rect", { x: 0, y: 0, width: CW, height: CH, rx: 2, class: "tk hid" }, tokLayer);
    g.setAttribute("transform", `translate(${x.toFixed(2)},${y})`);
    return g;
  };
  const pIn = Array.from({ length: NPROMPT }, (_, i) => chip(PX0 + i * PITCH, IN_Y));
  const first = chip(A.cx - CW / 2, OUT_Y);
  // Verdicts sit under the proposals they check (AR input slots 1-16)
  const arOut = Array.from({ length: WIN }, (_, i) => chip(AX0 + (i + 1) * PITCH, OUT_Y));
  const dIn = Array.from({ length: WIN }, (_, i) => chip(DX0 + i * PITCH, IN_Y));
  const dOut = Array.from({ length: WIN }, (_, i) => chip(DX0 + i * PITCH, OUT_Y));
  const train = Array.from({ length: WIN }, () => chip(0, 0));   // the proposals on their way, then the verifier's input
  const ancCopy = chip(0, 0);                                     // the anchor on its way, then the verifier's input
  const glider = chip(0, 0);                                      // the AR token on its way to become the anchor
  const labs = {
    aIn: text(fig, PX0, IN_Y - 6, "prompt", "io hid"), dIn: text(fig, DX0, IN_Y - 6, "anchor + 15 masks", "io hid"),
    aOut: text(fig, A.cx, OUT_Y + CH + 12, "first token", "io mid hid"), dOut: text(fig, D.cx, OUT_Y + CH + 12, "16 proposals", "io mid hid"),
    gain: text(fig, AX0 + NV * PITCH + 1, OUT_Y + CH - 1.5, "", "gain hid")
  };
  wrap.appendChild(svg);

  const phaseEl = document.getElementById("tr-phase");
  const caption = document.getElementById("tr-caption");
  // Stage guide above the figure: which of Prefill, Draft, Verify and Commit is under way
  const stepEls = Array.from(document.querySelectorAll("#tr-steps li"));
  const loopEl = document.getElementById("tr-loop");
  const STAGE = { intro: "prefill", prefill: "prefill", pout: "prefill", phold: "prefill",
    anchor: "draft", masks: "draft", draft: "draft", dout: "draft", dhold: "draft",
    send: "verify", verify: "verify", vout: "commit", vhold: "commit" };

  // ---------- state helpers ----------
  const clamp = (x) => Math.max(0, Math.min(1, x));
  const ease = (p) => (p < 0.5 ? 2 * p * p : 1 - Math.pow(-2 * p + 2, 2) / 2);
  const setCls = (e, v) => { if (e._c !== v) { e.setAttribute("class", v); e._c = v; } };
  const setAttr = (e, k, v) => {
    const key = "_a_" + k;
    if (e[key] === v) return;
    e[key] = v;
    if (v == null) e.removeAttribute(k); else e.setAttribute(k, v);
  };
  const setTxt = (e, v) => { if (e._t !== v) { e.textContent = v; e._t = v; } };
  const along = (pts, q) => {
    const seg = [];
    let total = 0;
    for (let i = 1; i < pts.length; i++) { const d = Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]); seg.push(d); total += d; }
    let s = q * total;
    for (let i = 0; i < seg.length; i++) {
      if (s <= seg[i] || i === seg.length - 1) {
        const f = seg[i] ? Math.min(1, s / seg[i]) : 1;
        return [pts[i][0] + (pts[i + 1][0] - pts[i][0]) * f, pts[i][1] + (pts[i + 1][1] - pts[i][1]) * f];
      }
      s -= seg[i];
    }
    return pts[pts.length - 1];
  };
  const place = (g, cx, cy) => setAttr(g, "transform", `translate(${(cx - CW / 2).toFixed(2)},${(cy - CH / 2).toFixed(2)})`);
  // A label keeps its old text while it fades out
  const label = (e, on, s, x) => {
    setCls(e, e._base + (on ? "" : " hid"));
    if (on) { setTxt(e, s); if (x != null) setAttr(e, "x", x.toFixed(1)); }
  };
  labs.aIn._base = "io"; labs.dIn._base = "io"; labs.aOut._base = "io mid"; labs.dOut._base = "io mid"; labs.gain._base = "gain";

  // Which state each column is in for a segment: being drawn by a pass, finished, or cleared
  const AR_BUILT = ["pout", "phold", "vout", "vhold", "end", "reset"];
  const DR_BUILT = ["dout", "dhold", "send"];        // the draft clears when the verification pass starts

  // Draw one column. tl is the time into its pass (null when not in a pass).
  function drawColumn(C, subs, built, tl, cur) {
    const inPass = tl != null, cleared = !inPass && !built;
    const curRow = cur ? cur.row : null;
    const shown = (r) => (cleared ? 0 : inPass ? clamp((tl - r.b0) / 0.18) : 1);
    const ran = (x) => (inPass ? tl >= x.b1 : true);
    subs.forEach((x) => {
      const b = x.kind === "att" ? !x.gap && x.row.att : x.kind === "mlp" ? !x.gap && x.row.mlp : null;
      if (!b) return;
      let c = "bx";
      if (cleared || (inPass && tl < x.b0)) c += " hid";
      else if (cur === x) c += " run";
      else if (ran(x)) c += " done";
      setCls(b, c);
    });
    C.rows.forEach((r) => {
      const o = shown(r), here = curRow === r;
      if (r.kind === "layer") {
        setCls(r.g, "ly" + (o <= 0 ? " hid" : here ? " run" : ""));
        if (r.first) setCls(r.mlp, "bx skipped" + (o <= 0 ? " hid" : ""));
      } else if (r.kind === "gap") {
        const f = here ? clamp((tl - r.b0) / (r.b1 - r.b0)) : inPass ? (tl >= r.b1 ? 1 : 0) : built ? 1 : 0;
        setCls(r.g, "gp" + (o <= 0 ? " hid" : here ? " run" : f >= 1 ? " done" : ""));
        setAttr(r.bar, "width", (f * r.barW).toFixed(2));
      } else if (r.kind === "skip") {
        const f = here ? ease(clamp((tl - r.b0) / (r.b1 - r.b0))) : o > 0 ? 1 : 0;
        setCls(r.g, "skipg" + (o <= 0 ? " hid" : here ? " run" : ""));
        setAttr(r.line, "y2", (r.y + 0.5 + (r.y2 - r.y - 0.5) * f).toFixed(2));
        setAttr(r.line, "marker-end", f >= 1 ? C.mk : null);
      } else setCls(r.g, "bx solo" + (o <= 0 ? " hid" : here ? " run" : ran(r) ? " done" : ""));
      setAttr(r.g, "opacity", o > 0 && o < 1 ? o.toFixed(2) : null);
      if (r.arrow) setCls(r.arrow, "cn" + (o <= 0 ? " hid" : here ? " on" : ""));
    });
    if (C.frames) C.frames.forEach((f) => {
      const r = C.rows.find((x) => x.kind === "layer" && x.l === f.la);
      setCls(f.el, "pair" + (shown(r) <= 0 ? " hid" : ""));
    });
    const head = C.rows[C.rows.length - 1];
    setCls(C.outArrow, "cn" + (shown(head) <= 0 ? " hid" : inPass && tl >= head.b1 - 0.05 ? " on" : ""));
  }

  // ---------- draw a frame ----------
  function draw(t) {
    if (!Number.isFinite(t)) t = 0;
    let tm = t % LOOP;
    if (tm < 0) tm += LOOP;
    const S = SEG.find((x) => tm < x.t1) || SEG[SEG.length - 1];
    const tl = tm - S.t0, p = clamp(tl / (S.t1 - S.t0));
    const n = S.name, r = S.r, k = r >= 0 ? COMMITS[r] : 0;
    const aPass = n === "prefill" || n === "verify", dPass = n === "draft";
    const aCur = aPass ? SA.find((x) => tl >= x.b0 && tl < x.b1) : null;
    const dCur = dPass ? SD.find((x) => tl >= x.b0 && tl < x.b1) : null;
    // With reduced motion the end frame is the only frame shown, so it keeps the draft path too
    const summary = n === "end" && REDUCED && !playing;

    drawColumn(AC, SA, AR_BUILT.includes(n), aPass ? tl : null, aCur);
    drawColumn(DC, SD, DR_BUILT.includes(n) || summary, dPass ? tl : null, dCur);
    setCls(fig, "t-fig" + (n === "reset" || (n === "intro" && tl < FADE_IN) ? " gone" : ""));

    // KV cache: entries appear as the prefill writes them and then stay
    const kvBusy = (cur, kv) => cur && (cur.gap ? kvOf(cur.row.first) === kv : cur.kind === "att" && kvOf(cur.l) === kv);
    KVS.forEach((kv) => {
      const have = n !== "intro" && !(n === "prefill" && tl < kv.tw);
      const w = kvBusy(aCur, kv), rd = kvBusy(dCur, kv);
      setCls(kv.g, "kv" + (have ? "" : " hid") + (w ? " w" : rd ? " rd" : ""));
    });
    const isOn = (e) => e._c && !e._c.includes("hid");
    WRITES.forEach((x) => {
      const vis = isOn(x.row.g) && isOn(x.kv.g);
      setCls(x.el, "wire w" + (vis ? "" : " hid") + (vis && aCur && aCur.row === x.row && (aCur.gap || aCur.kind === "att") ? " on" : ""));
    });
    READS.forEach((x) => {
      const vis = isOn(x.row.g);
      setCls(x.el, "wire r" + (vis ? "" : " hid") + (vis && dCur && dCur.row === x.row && (dCur.gap || dCur.kind === "att") ? " on" : ""));
    });

    // ----- tokens -----
    const pre = ["intro", "prefill", "pout", "phold"].includes(n);
    const verRow = ["verify", "vout", "vhold", "end", "reset"].includes(n);   // anchor + proposals at the AR input
    const verOut = ["vout", "vhold", "end", "reset"].includes(n);
    const tail = n === "anchor" && r > 0 && tl < 0.3;                        // last verdicts linger as the anchor leaves
    const vk = n === "anchor" && r > 0 ? COMMITS[r - 1] : k;                 // the round whose verdicts are on screen
    const dDim = n === "send" || summary;                                    // the draft's rows stay, faded, until it clears
    const dInOn = ["masks", "draft", "dout", "dhold"].includes(n) || dDim;
    const dOutOn = ["dout", "dhold"].includes(n) || dDim;

    // Prompt: appears in the intro and stays until the first anchor leaves the AR backbone
    const nP = n === "intro" ? (tl < FADE_IN + 0.05 ? 0 : Math.min(NPROMPT, Math.floor((tl - FADE_IN - 0.05) / 0.16) + 1)) : NPROMPT;
    pIn.forEach((g, i) => setCls(g, "tk pr" + (pre && i < nP ? "" : " hid")));
    setCls(first, "tk ar" + (n === "pout" || n === "phold" ? "" : " hid"));
    // Verdicts: accepted proposals, the AR token in place of the first mismatch, discarded ones
    arOut.forEach((g, i) => {
      const kind = i < vk - 1 ? "ok" : i === vk - 1 ? "ar" : "rej";
      const on = (verOut && (n !== "vout" || tl >= i * 0.03)) || (tail && i !== vk - 1);
      setCls(g, "tk " + kind + (on ? "" : " hid"));
    });
    label(labs.gain, n === "vout" || n === "vhold" || tail, "+" + vk);
    // Draft window and draft output
    dIn.forEach((g, i) => {
      let on = dInOn;
      if (n === "masks" && i > 0) on = tl >= 0.05 + (i - 1) * 0.035;
      setCls(g, "tk " + (i === 0 ? "anc" : "msk") + (on ? "" : " hid") + (dDim ? " dim" : ""));
    });
    dOut.forEach((g, i) => setCls(g, "tk prop" + (dOutOn && (n !== "dout" || tl >= i * 0.03) ? "" : " hid") + (dDim ? " dim" : "")));
    // The anchor and the proposals travel to the AR input, then stay there as the verifier's input
    const tau = n === "send" ? ease(clamp(tl / T_TRAIN)) * T_TRAIN : Infinity;
    train.forEach((g, i) => {
      if (n === "send" || verRow) {
        const P = TRAIN[i], [cx, cy] = along(P.pts, clamp((TRAIN_V * (tau - (WIN - 1 - i) * DEP)) / P.len));
        place(g, cx, cy);
        setCls(g, "tk prop");
      } else setCls(g, "tk prop hid");
    });
    if (n === "send" || verRow) {
      const [cx, cy] = along(ANC.pts, clamp((TRAIN_V * tau) / ANC.len));
      place(ancCopy, cx, cy);
      setCls(ancCopy, "tk anc");
    } else setCls(ancCopy, "tk anc hid");
    // The AR token travels from the AR output to the draft window, where it becomes the anchor
    if (n === "anchor") {
      const sx = r === 0 ? A.cx : AX0 + vk * PITCH + CW / 2;
      const pts = glidePath(sx);
      const [cx, cy] = along(pts, ease(p));
      place(glider, cx, cy);
      setCls(glider, "tk ar");
      const rp = pts.map((q) => q.slice());
      rp[0][1] = OUT_Y + CH + 1; rp[rp.length - 1][1] = IN_Y - 1.5;
      setAttr(routeA, "d", pathD(rp));
    } else setCls(glider, "tk ar hid");
    setCls(routeA, "route ra" + (n === "anchor" ? "" : " hid"));
    setCls(routeB, "route rb" + (n === "send" ? "" : " hid"));

    // Feeds: a bracket under the tokens that go into a pass, and a connector into the embedding
    const feedA = pre && n !== "intro" ? [PX0, PX0 + rowW(NPROMPT)] : verRow ? [AX0, AX0 + rowW(NV)] : null;
    const feedD = ["draft", "dout", "dhold"].includes(n) || dDim ? [DX0, DX0 + rowW(WIN)] : null;
    [[AC, feedA, aCur], [DC, feedD, dCur]].forEach(([C, f, cur]) => {
      if (f) {
        const y0 = IN_Y + CH + 2, y1 = y0 + 4, xs = Math.min(Math.max(C.fx, f[0]), f[1]);
        setAttr(C.feed, "d", `M${f[0].toFixed(1)},${y0} V${y1} H${f[1].toFixed(1)} V${y0}`);
        setAttr(C.inArrow, "d", `M${xs.toFixed(1)},${y1} H${C.fx} V${GEO.emb.y - 1.5}`);
      }
      setCls(C.feed, "feed" + (f ? "" : " hid"));
      setCls(C.inArrow, "cn" + (f ? "" : " hid") + (cur && cur.kind === "emb" ? " on" : ""));
    });

    // Labels on the token rows
    label(labs.aIn, (pre && nP > 0) || verRow, pre ? "prompt" : "anchor + 16 proposals", pre ? PX0 : AX0);
    label(labs.dIn, dInOn, "anchor + 15 masks");
    label(labs.aOut, n === "pout" || n === "phold" || verOut || tail, n === "pout" || n === "phold" ? "first token" : `${vk - 1} accepted + 1 AR token`);
    label(labs.dOut, dOutOn, "16 proposals");

    // On phones the figure scrolls sideways: follow the column that is working
    if (overflowing()) {
      const toDraft = ["masks", "draft", "dout", "dhold"].includes(n) || (n === "anchor" && p > 0.45) || (n === "send" && p < 0.3);
      const left = toDraft ? scroller.scrollWidth - scroller.clientWidth : 0;
      if (scroller._tgt !== left) {
        scroller._tgt = left;
        if (scroller.scrollTo) scroller.scrollTo({ left, behavior: REDUCED ? "auto" : "smooth" });
        else scroller.scrollLeft = left;
      }
    } else scroller._tgt = undefined;

    // ----- phase line and caption -----
    const R = `ROUND ${r + 1}`;
    const where = (cur) => !cur ? "" : cur.kind === "emb" ? "EMBEDDING" : cur.kind === "head" ? "NORM / LM HEAD"
      : cur.kind === "skip" ? "SKIP LAYERS 0–19" : cur.gap ? `LAYERS ${cur.row.first}–${cur.row.last}`
      : `LAYER ${cur.l} · ${cur.kind === "att" ? "ATTENTION" : "FFN"}`;
    let phase = "", cap = "";
    switch (n) {
      case "intro": phase = `PROMPT · ${NPROMPT} TOKENS`; cap = CAP.intro; break;
      case "prefill": phase = `PREFILL · g = 0 · ${where(aCur)}`; cap = CAP.prefill; break;
      case "pout": case "phold": phase = "PREFILL · FIRST TOKEN"; cap = CAP.pout; break;
      case "anchor": phase = `${R} · ANCHOR`; cap = r ? CAP.anchor : CAP.anchor0; break;
      case "masks": phase = `${R} · ANCHOR + 15 MASKS`; cap = CAP.masks; break;
      case "draft": phase = `${R} · DRAFT · g = 1 · ${where(dCur)}`;
        cap = dCur && (dCur.kind === "emb" || dCur.kind === "skip") ? CAP.skip : CAP.pairs; break;
      case "dout": case "dhold": phase = `${R} · 16 PROPOSALS`; cap = CAP.dout; break;
      case "send": phase = `${R} · TO THE AR BACKBONE`; cap = CAP.send; break;
      case "verify": phase = `${R} · VERIFY · g = 0 · ${where(aCur)}`; cap = CAP.verify; break;
      case "vout": case "vhold": phase = `${R} · +${k} TOKENS`; cap = CAP.vout(k); break;
      default: phase = `${COMMITS.length} ROUNDS · +${TOTAL} TOKENS`; cap = CAP.end;
    }
    setTxt(phaseEl, phase.replace(/ · $/, "").split(" · ").map((s) => s.replace(/ /g, " ")).join(" · "));
    if (caption._h !== cap) { caption.textContent = cap; caption._h = cap; }
    const st = summary ? "" : STAGE[n] || "";
    stepEls.forEach((li) => {
      const on = li.dataset.st === st;
      setCls(li, on ? "on" : "");
      setAttr(li, "aria-current", on ? "step" : null);
    });
    // The Commit-to-Draft arrow lights up while a new round starts from the new anchor
    if (loopEl) setCls(loopEl, "tr-loop" + (n === "anchor" && r > 0 ? " on" : ""));
  }

  // ---------- caption height ----------
  function fitCaption(force) {
    const w = caption.clientWidth;
    if (!w || (!force && w === caption._fw)) return;
    caption._fw = w;
    const probe = caption.cloneNode(false);
    probe.removeAttribute("id");
    probe.style.cssText = `position:absolute;visibility:hidden;left:-9999px;top:0;width:${w}px;min-height:0;margin:0`;
    caption.parentNode.appendChild(probe);
    let h = 0;
    CAPS.forEach((c) => { probe.textContent = c; h = Math.max(h, probe.offsetHeight); });
    probe.remove();
    caption.style.minHeight = h + "px";
  }

  // ---------- controls and clock ----------
  const params = new URLSearchParams(location.search);
  const tParam = params.has("t") ? parseFloat(params.get("t")) : NaN;
  const fixed = Number.isFinite(tParam) ? tParam : null;
  let clock = fixed != null ? fixed : REDUCED ? STILL : 0;
  let playing = false, last = null, visible = false, started = fixed != null;
  const playBtn = document.getElementById("tr-play");
  const setPlaying = (v) => { playing = v; playBtn.textContent = v ? "Pause" : "Play"; };
  function frame(ts) {
    const dt = last == null ? 0 : Math.min(0.1, (ts - last) / 1000);
    last = ts;
    if (playing && visible) { clock += dt; draw(clock); }
    requestAnimationFrame(frame);
  }
  playBtn.addEventListener("click", () => setPlaying(!playing));
  document.getElementById("tr-replay").addEventListener("click", () => { clock = 0; setPlaying(true); draw(clock); });
  if ("IntersectionObserver" in window) {
    let collapsed = false; // hidden by the hero opening (display: none)
    new IntersectionObserver((es) => {
      es.forEach((e) => { if (!e.boundingClientRect.height) collapsed = true; });
      visible = es[es.length - 1].isIntersecting;
      if (visible && collapsed) { // shown again by "Let it draft": start over, like the decoding replay
        collapsed = false;
        if (fixed == null) { clock = REDUCED ? STILL : 0; started = false; setPlaying(false); draw(clock); }
      }
      if (visible && !started) { started = true; if (!REDUCED) setPlaying(true); }
    }, { threshold: 0.2 }).observe(demo);
  } else { visible = true; if (!REDUCED && fixed == null) setPlaying(true); }
  draw(clock);
  fitCaption(true);
  if ("ResizeObserver" in window) {
    const ro = new ResizeObserver(() => setTimeout(() => { fitCaption(false); overflowing(); }, 0));
    ro.observe(caption);
    ro.observe(scroller);
  }
  window.addEventListener("resize", () => requestAnimationFrame(overflowing));
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(() => fitCaption(true));
  requestAnimationFrame(frame);

  window.TRProto = {
    seek(t) { setPlaying(false); clock = Number.isFinite(t) ? t : 0; draw(clock); },
    marks: { LOOP, A_T, D_T, STILL, SEG: SEG.map((x) => `${x.name}${x.r >= 0 ? x.r : ""} ${x.t0.toFixed(2)}`) }
  };
})();
