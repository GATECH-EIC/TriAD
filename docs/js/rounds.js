// Three lanes on one clock: AR decoding, a full-depth LoRA draft, and the TriAD shallow draft.
// Each sublayer takes time in proportion to its projection weights (attention 21.7%, FFN 78.3%).
(function () {
  const root = document.getElementById("rounds");
  if (!root) return;

  const N = 36, FIRST = 20, ATT = 0.217, MLP = 0.783;
  const T = 1.5;               // seconds for one full 36-layer pass
  const UNIT = T / N;          // seconds per layer-equivalent of weights
  const DUR = 18;              // seconds on the shared clock
  const HOLD = 3.5;            // pause on the final state before replay
  // Tokens committed per round (accepted prefix + 1 verifier token), shared by both drafts.
  const COMMITS = [8, 6, 9, 7, 5, 8, 7, 9, 6, 8, 7, 8];

  // Sublayers executed by one pass, in order, with cumulative cost.
  function passPlan(shallow) {
    const subs = [];
    for (let l = 0; l < N; l++) {
      if (shallow && l < FIRST) continue;
      subs.push({ l, s: 0, c: ATT });
      if (!shallow || (l - FIRST) % 2 === 1) subs.push({ l, s: 1, c: MLP });
    }
    let acc = 0;
    subs.forEach((x) => { x.t0 = acc; acc += x.c; x.t1 = acc; });
    return { subs, cost: acc };
  }
  const FULL = passPlan(false), SHALLOW = passPlan(true);
  const shallowShare = Math.round((SHALLOW.cost / FULL.cost) * 100); // 27

  const LANES = [
    { key: "ar", name: "AR decoding", sub: "Frozen Qwen3-8B · 36 layers · one token per pass" },
    { key: "full", name: "Full-depth draft", sub: "LoRA on all 36 layers · a draft pass reads 100% of the weights" },
    { key: "triad", name: '<span class="red">TriAD</span> draft', ours: true,
      sub: `Layers 20–35 · FFN skipped in layers 20, 22, …, 34 · a draft pass reads ${shallowShare}% of the weights` }
  ];

  function schedule(key) {
    const ph = [];
    let t = 0, r = 0;
    for (;;) {
      if (key === "ar") {
        const d = FULL.cost * UNIT;
        if (t + d > DUR + 1e-6) break;
        ph.push({ type: "ar", plan: FULL, t0: t, t1: t + d, n: r + 1, gain: 1 });
        t += d;
      } else {
        const dp = key === "triad" ? SHALLOW : FULL;
        const d1 = dp.cost * UNIT, d2 = FULL.cost * UNIT;
        if (t + d1 + d2 > DUR + 1e-6) break;
        const k = COMMITS[r % COMMITS.length];
        ph.push({ type: "draft", plan: dp, t0: t, t1: t + d1, n: r + 1, gain: 0 });
        ph.push({ type: "verify", plan: FULL, t0: t + d1, t1: t + d1 + d2, n: r + 1, gain: k });
        t += d1 + d2;
      }
      r++;
    }
    return ph;
  }

  // Static cell role for a lane in a given pass type.
  function role(key, type, l, s) {
    if (type !== "draft") return "fz";
    if (key === "triad") {
      if (l < FIRST) return "off";
      if (s === 1 && (l - FIRST) % 2 === 0) return "sk";
    }
    return "ad";
  }

  // ---------- build ----------
  const lanes = LANES.map((L) => {
    const el = document.createElement("div");
    el.className = "rlane" + (L.ours ? " ours" : "");
    el.innerHTML = `
      <div class="rl-name"><b>${L.name}</b><span class="rl-sub">${L.sub}</span>
        <span class="rl-phase"><i></i><em>READY</em></span></div>
      <div class="rl-win"><span class="rl-wlab">WINDOW</span><div class="rl-chips"></div></div>
      <div class="rl-strip"><div class="rl-layers"></div>
        ${L.key === "triad" ? '<div class="rl-skipnote"><span>layers 0–19 skipped</span></div>' : ""}</div>
      <div class="rl-count"><b>0</b><span>tokens</span></div>
      <div class="rl-tl">TIMELINE</div>
      <div class="rl-time"><div class="rl-track"></div></div>`;
    root.appendChild(el);
    const layersEl = el.querySelector(".rl-layers");
    const cells = [];
    for (let l = 0; l < N; l++) {
      const col = document.createElement("div");
      col.className = "rl-l";
      col.title = "Layer " + l;
      const a = document.createElement("i"), m = document.createElement("i");
      a.className = "rc"; m.className = "rc";
      col.append(a, m);
      layersEl.appendChild(col);
      cells.push([a, m]);
    }
    const chips = [];
    const chipsEl = el.querySelector(".rl-chips");
    for (let j = 0; j < 16; j++) { const c = document.createElement("i"); chipsEl.appendChild(c); chips.push(c); }
    return {
      L, el, cells, chips,
      phaseEl: el.querySelector(".rl-phase"), phaseTxt: el.querySelector(".rl-phase em"),
      countEl: el.querySelector(".rl-count b"), track: el.querySelector(".rl-track"),
      ph: schedule(L.key), segs: [], view: null, done: -1, cur: null, chipKey: null
    };
  });

  // Layer index ruler aligned with the strips.
  const ruler = document.createElement("div");
  ruler.className = "rlane ruler";
  let marks = "";
  for (let l = 0; l < N; l++) marks += `<span${l === FIRST ? ' class="hot"' : ""}>${[0, 10, 20, 30, 35].includes(l) ? l : ""}</span>`;
  ruler.innerHTML = `<div class="rl-name"></div><div class="rl-win"></div><div class="rl-strip"><div class="rl-ruler">${marks}</div></div><div class="rl-count"></div>`;
  root.appendChild(ruler);

  // ---------- draw ----------
  function setView(S, type, idx) {
    const key = type + ":" + idx; // a new pass always starts from an empty strip
    if (S.view === key) return;
    S.view = key;
    S.el.classList.toggle("skipping", S.L.key === "triad" && type === "draft");
    S.cells.forEach((pair, l) => pair.forEach((c, s) => { c.className = "rc " + role(S.L.key, type, l, s); }));
    S.done = -1;
    S.cur = null;
  }

  function setChips(S, key, fn) {
    if (S.chipKey === key) return;
    S.chipKey = key;
    S.chips.forEach((c, j) => { c.className = fn(j); });
  }

  function drawLane(S, clock) {
    const ph = S.ph;
    let i = ph.findIndex((p) => clock < p.t1);
    const finished = i === -1;
    if (finished) i = ph.length - 1;
    const p = ph[i];

    // timeline segments
    for (let j = 0; j <= i; j++) {
      const q = ph[j];
      if (clock < q.t0) break;
      let seg = S.segs[j];
      if (!seg) {
        seg = document.createElement("span");
        seg.className = "sg " + (q.type === "draft" ? "sg-draft" : "sg-pass");
        seg.style.left = (q.t0 / DUR) * 100 + "%";
        S.track.appendChild(seg);
        S.segs[j] = seg;
      }
      const end = Math.min(clock, q.t1);
      seg.style.width = ((end - q.t0) / DUR) * 100 + "%";
      if (q.gain && clock >= q.t1 && !seg.textContent) seg.textContent = "+" + q.gain;
    }

    // tokens committed
    let tokens = 0;
    for (const q of ph) if (q.t1 <= clock) tokens += q.gain;
    S.countEl.textContent = tokens;

    // phase label
    const label = finished ? (S.L.key === "ar" ? `PASS ${p.n} · DONE` : `ROUND ${p.n} · DONE`)
      : p.type === "ar" ? `PASS ${p.n} · DECODE 1 TOKEN`
      : p.type === "draft" ? `ROUND ${p.n} · DRAFT · g = 1`
      : `ROUND ${p.n} · VERIFY · g = 0`;
    if (S.phaseTxt.textContent !== label) S.phaseTxt.textContent = label;
    S.phaseEl.classList.toggle("draft", !finished && p.type === "draft");

    // layer strip
    setView(S, p.type, i);
    const u = finished ? Infinity : (clock - p.t0) / UNIT;
    const subs = p.plan.subs;
    let done = -1, cur = null;
    for (let k = 0; k < subs.length; k++) {
      if (subs[k].t1 <= u) done = k;
      else { cur = k; break; }
    }
    if (done < S.done) S.done = -1;
    for (let k = S.done + 1; k <= done; k++) S.cells[subs[k].l][subs[k].s].classList.add("on");
    S.done = done;
    if (S.cur !== cur) {
      if (S.cur != null) { const o = subs[S.cur]; if (o) S.cells[o.l][o.s].classList.remove("cur"); }
      if (cur != null) S.cells[subs[cur].l][subs[cur].s].classList.add("cur");
      S.cur = cur;
    }

    // window chips
    if (p.type === "ar") {
      setChips(S, "ar", (j) => (j === 0 ? "tok1" : "hid"));
    } else if (p.type === "draft" && !finished) {
      setChips(S, "draft", (j) => (j === 0 ? "anc" : "msk"));
    } else {
      const k = p.gain;
      const prog = finished ? 1 : (clock - p.t0) / (p.t1 - p.t0);
      const shown = prog < 0.62 ? 0 : Math.min(16, Math.floor(((prog - 0.62) / 0.3) * 16) + 1);
      setChips(S, "verify" + shown + ":" + k, (j) => {
        if (j >= shown) return "prop";
        return j < k - 1 ? "ok" : j === k - 1 ? "ver" : "rej";
      });
    }
  }

  const result = document.getElementById("rounds-result");
  function draw() {
    lanes.forEach((S) => drawLane(S, clock));
    if (clock >= DUR) {
      const [a, f, t] = lanes.map((S) => S.countEl.textContent);
      result.innerHTML = `In the same time, AR commits <b>${a}</b> tokens, the full-depth draft <b>${f}</b>, and TriAD <b class="red">${t}</b>.`;
    } else if (result.textContent) result.textContent = "";
  }

  // ---------- clock ----------
  let clock = 0, hold = 0, playing = false, visible = false, started = false, last = null;
  const playBtn = document.getElementById("rounds-play");

  function reset() {
    clock = 0; hold = 0;
    lanes.forEach((S) => { S.segs.forEach((s) => s.remove()); S.segs = []; S.view = null; S.chipKey = null; S.done = -1; S.cur = null; });
  }
  function setPlaying(v) { playing = v; playBtn.textContent = v ? "Pause" : "Play"; }

  function frame(ts) {
    const dt = last == null ? 0 : Math.min(0.1, (ts - last) / 1000);
    last = ts;
    if (playing && visible) {
      if (clock < DUR) clock = Math.min(DUR, clock + dt);
      else if ((hold += dt) > HOLD) reset();
      draw();
    }
    requestAnimationFrame(frame);
  }

  playBtn.addEventListener("click", () => {
    if (!playing && clock >= DUR) reset();
    setPlaying(!playing);
  });
  document.getElementById("rounds-replay").addEventListener("click", () => { reset(); setPlaying(true); draw(); });

  if ("IntersectionObserver" in window) {
    new IntersectionObserver((es) => {
      visible = es[0].isIntersecting;
      if (visible && !started) { started = true; setPlaying(true); }
    }, { threshold: 0.25 }).observe(document.getElementById("rounds-demo"));
  } else { visible = true; setPlaying(true); }

  if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) { clock = DUR; started = true; }
  draw();
  requestAnimationFrame(frame);

  // Jump to a moment on the clock (handy for screenshots): TriADRounds.seek(seconds).
  window.TriADRounds = {
    seek(t) { setPlaying(false); reset(); clock = Math.max(0, Math.min(DUR, t)); draw(); }
  };
})();
