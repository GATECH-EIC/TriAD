// Charts: SVD projection lines, refinement bars, speedup bars, quality table.
(function () {
  const D = window.TRIAD;
  const NS = "http://www.w3.org/2000/svg";
  const el = (tag, attrs, parent) => {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  };
  const txt = (s, attrs, parent) => { const t = el("text", attrs, parent); t.textContent = s; return t; };

  // ---------- 1. SVD projection (avg score vs rank) ----------
  // Drawn at the box's own width (one SVG unit is one CSS pixel), so the text keeps its size whether the
  // chart sits beside the refinement chart or spans the column. Narrow boxes get a compact layout, and
  // boxes narrower than MIN_W (phones) scroll sideways. A resize redraws it without replaying the lines.
  (function svdChart() {
    const box = document.getElementById("svd-chart");
    if (!box) return;
    const MIN_W = 380;
    const colors = { instruct: ["#2d2d31", "#6f6c67", "#a39e96"], base: ["#c4232f", "#e0656b", "#f0a3a6"] };
    let kind = "all", shown = false, builtW = 0, series = [];

    function highlight(k, hot) {
      series.forEach((o) => {
        const dim = (k !== "all" && o.s.kind !== k) || (hot && hot !== o);
        [o.line, o.full, o.conn, o.name, ...o.dots].forEach((e) => e.classList.toggle("dim", dim));
        o.line.classList.toggle("hot", hot === o);
      });
    }

    function build() {
      const cw = Math.round(box.clientWidth);
      if (!cw) return;
      const W = Math.max(cw, MIN_W);
      if (cw === builtW) return; // keyed on the measured width, so a box below MIN_W still gets its explicit width
      builtW = cw;
      const narrow = W < 720;
      const H = 390; // a shorter plot would push the spread model labels beside the wrong "Full" markers
      const m = narrow ? { l: 34, r: 136, t: 30, b: 52 } : { l: 48, r: 170, t: 30, b: 40 };
      box.textContent = "";
      const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Average score versus SVD rank for six diffusion models" }, box);
      svg.style.width = W > cw ? W + "px" : "";
      const xs = D.svdRanks.length + 1; // + "Full"
      const X = (i) => m.l + (i / (xs - 1)) * (W - m.l - m.r);
      const Y = (v) => m.t + (1 - v / 75) * (H - m.t - m.b);
      const grid = el("g", { class: "grid" }, svg);
      const axis = el("g", { class: "axis" }, svg);
      [0, 25, 50, 75].forEach((v) => {
        el("line", { x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v) }, grid);
        txt(v, { x: m.l - 10, y: Y(v) + 4, "text-anchor": "end" }, axis);
      });
      D.svdRanks.concat(["Full"]).forEach((r, i) => {
        const lab = i === xs - 1 ? "Full" : narrow ? String(r) : "r=" + r;
        txt(lab, { x: X(i), y: H - m.b + 22, "text-anchor": "middle" }, axis);
      });
      if (narrow) txt("SVD rank r", { x: (m.l + X(xs - 1)) / 2, y: H - 6, "text-anchor": "middle", class: "chart-lbl" }, svg);
      txt("Average score (%)", { x: 0, y: 11, class: "chart-lbl" }, svg);

      const count = { instruct: 0, base: 0 };
      series = D.svdProjection.map((s) => {
        const c = colors[s.kind][count[s.kind]++];
        const pts = s.avg.map((v, i) => [X(i), Y(v)]);
        const g = el("g", { "data-kind": s.kind }, svg);
        const line = el("path", { class: "svd-line", d: "M" + pts.map((p) => p.join(",")).join(" L"), stroke: c }, g);
        const len = 2000;
        line.style.strokeDasharray = len; line.style.strokeDashoffset = shown ? 0 : len;
        const dots = pts.map((p) => el("circle", { class: "svd-pt", cx: p[0], cy: p[1], r: 3.2, fill: c }, g));
        const full = el("line", { class: "svd-full", x1: X(xs - 1) - 10, x2: X(xs - 1) + 10, y1: Y(s.full), y2: Y(s.full), stroke: c, "stroke-width": 3, "stroke-dasharray": "3 2" }, g);
        const conn = el("path", { class: "svd-line", d: `M${pts[pts.length - 1].join(",")} L${X(xs - 1) - 10},${Y(s.full)}`, stroke: c, "stroke-dasharray": "2 4", "stroke-width": 1.2 }, g);
        const name = txt(s.name, { class: "svd-name", x: X(xs - 1) + 18, y: Y(s.full) + 4, fill: c }, g);
        return { s, g, line, dots, full, conn, name };
      });
      // Spread labels that collide.
      const ys = series.map((o) => ({ o, y: Y(o.s.full) })).sort((a, b) => a.y - b.y);
      for (let i = 1; i < ys.length; i++) if (ys[i].y - ys[i - 1].y < 14) ys[i].y = ys[i - 1].y + 14;
      ys.forEach(({ o, y }) => o.name.setAttribute("y", y + 4));

      series.forEach((o) => {
        o.g.addEventListener("mouseenter", () => highlight(kind, o));
        o.g.addEventListener("mouseleave", () => highlight(kind, null));
        o.g.style.cursor = "pointer";
      });
      highlight(kind, null);
    }

    document.querySelectorAll("#svd-filter .seg-btn").forEach((b) => b.addEventListener("click", () => {
      document.querySelectorAll("#svd-filter .seg-btn").forEach((x) => x.classList.toggle("is-on", x === b));
      kind = b.dataset.kind; highlight(kind, null);
    }));
    build();
    if ("ResizeObserver" in window) new ResizeObserver(build).observe(box);
    else window.addEventListener("resize", build);
    onVisible(box, () => {
      build(); box.getBoundingClientRect(); // first draw without ResizeObserver; the flush keeps the draw-in transition
      shown = true;
      series.forEach((o, i) => {
        o.line.style.transition = `stroke-dashoffset 1.4s ${i * 0.12}s ease-out, opacity .25s, stroke-width .25s`;
        o.line.style.strokeDashoffset = 0;
      });
    });
  })();

  // ---------- 2. Refinement bars ----------
  (function refineChart() {
    const box = document.getElementById("refine-chart");
    if (!box) return;
    let shown = false;
    function draw(i) {
      const M = D.svdRefinement[i];
      box.innerHTML = M.tasks.map((t) => `
        <div class="rf-task">
          <div class="rf-bars">
            <div class="rf-bar rf-svd" data-h="${t.svd}"><span>${t.svd.toFixed(1)}</span></div>
            <div class="rf-bar rf-ref" data-h="${t.refined}"><span>${t.refined.toFixed(1)}</span></div>
            <div class="rf-bar rf-full" data-h="${t.full}"><span>${t.full.toFixed(1)}</span></div>
          </div>
          <div class="rf-name">${t.task}</div>
        </div>`).join("");
      if (shown) grow();
    }
    function grow() {
      requestAnimationFrame(() => box.querySelectorAll(".rf-bar").forEach((b) => {
        b.style.height = Math.max(1, (parseFloat(b.dataset.h) / 90) * 100) + "%";
      }));
    }
    document.querySelectorAll("#refine-model .seg-btn").forEach((b) => b.addEventListener("click", () => {
      document.querySelectorAll("#refine-model .seg-btn").forEach((x) => x.classList.toggle("is-on", x === b));
      draw(+b.dataset.i);
    }));
    draw(0);
    onVisible(box, () => { shown = true; grow(); });
  })();

  // ---------- 3. Speedup / tau grouped bars ----------
  (function speedChart() {
    const box = document.getElementById("speed-chart");
    if (!box) return;
    const W = 1000, H = 330, m = { l: 44, r: 8, t: 20, b: 44 };
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Speedup and acceptance length by benchmark" }, box);
    const methods = ["EAGLE-3", "DFlash", "TriAD"];
    const colors = { "EAGLE-3": "#c9c4bc", DFlash: "#6f6c67", TriAD: "#c4232f" };
    const tasks = D.speedTasks;
    const gw = (W - m.l - m.r) / tasks.length;
    const bw = gw * 0.2;
    const grid = el("g", { class: "grid" }, svg);
    const axis = el("g", { class: "axis" }, svg);
    const gridLines = [];
    for (let k = 0; k <= 7; k++) {
      gridLines.push({ line: el("line", { x1: m.l, x2: W - m.r }, grid), label: txt("", { x: m.l - 8, "text-anchor": "end" }, axis) });
    }
    tasks.forEach((t, i) => {
      const x = m.l + gw * (i + 0.5);
      txt(t, { x, y: H - m.b + 22, "text-anchor": "middle", "font-weight": t === "Avg." ? 600 : 400 }, axis);
      if (t === "Avg.") el("rect", { x: m.l + gw * i + 2, y: m.t - 10, width: gw - 4, height: H - m.t - m.b + 10, fill: "rgba(196,35,47,.04)", rx: 6 }, grid);
    });
    const bars = {}, labels = {};
    methods.forEach((meth, j) => {
      bars[meth] = []; labels[meth] = [];
      tasks.forEach((t, i) => {
        const x = m.l + gw * (i + 0.5) + (j - 1) * (bw + 4) - bw / 2;
        bars[meth].push(el("rect", { class: "bar", x, width: bw, y: H - m.b, height: 0, fill: colors[meth], rx: 2.5 }, svg));
        labels[meth].push(txt("", { class: "bar-lbl" + (meth === "TriAD" ? " ours" : ""), x: x + bw / 2, y: H - m.b, "text-anchor": "middle" }, svg));
      });
    });
    let T = "T0", metric = "speedup", visible = false;
    function update() {
      const max = metric === "speedup" ? 7 : 10;
      const step = metric === "speedup" ? 1 : 2;
      const Y = (v) => m.t + (1 - v / max) * (H - m.t - m.b);
      gridLines.forEach((g, k) => {
        const v = k * step;
        const show = v <= max;
        g.line.setAttribute("y1", Y(v)); g.line.setAttribute("y2", Y(v));
        g.line.style.opacity = show ? 1 : 0;
        g.label.setAttribute("y", Y(v) + 4);
        g.label.textContent = show ? (metric === "speedup" ? v + "×" : v) : "";
      });
      methods.forEach((meth) => {
        D.speed[T][meth][metric].forEach((v, i) => {
          const val = visible ? v : 0;
          bars[meth][i].setAttribute("y", Y(val));
          bars[meth][i].setAttribute("height", Math.max(0, H - m.b - Y(val)));
          labels[meth][i].setAttribute("y", Y(val) - 5);
          labels[meth][i].textContent = visible ? v.toFixed(2) : "";
        });
      });
    }
    document.querySelectorAll("#speed-temp .seg-btn").forEach((b) => b.addEventListener("click", () => {
      document.querySelectorAll("#speed-temp .seg-btn").forEach((x) => x.classList.toggle("is-on", x === b));
      T = b.dataset.t; update();
    }));
    document.querySelectorAll("#speed-metric .seg-btn").forEach((b) => b.addEventListener("click", () => {
      document.querySelectorAll("#speed-metric .seg-btn").forEach((x) => x.classList.toggle("is-on", x === b));
      metric = b.dataset.m; update();
    }));
    update();
    onVisible(box, () => { visible = true; update(); });
  })();

  // ---------- 4. Quality table ----------
  (function qualityTable() {
    const t = document.getElementById("quality-table");
    if (!t) return;
    const cols = D.qualityCols;
    // Header row 1: model names with colspans.
    let h1 = "<tr><th rowspan='2'>Benchmark</th>";
    for (let i = 0; i < cols.length;) {
      let j = i;
      while (j < cols.length && cols[j].model === cols[i].model) j++;
      h1 += `<th colspan="${j - i}" class="${cols[i].ours ? "ours" : ""}">${cols[i].model}</th>`;
      i = j;
    }
    h1 += "</tr>";
    const h2 = "<tr>" + cols.map((c) => `<th class="mode ${c.ours ? "ours" : ""}">${c.mode}</th>`).join("") + "</tr>";
    let body = "", group = null;
    D.quality.forEach((r) => {
      if (r.group && r.group !== group) {
        group = r.group;
        body += `<tr class="grp"><td colspan="${cols.length + 1}">${group.toUpperCase()}</td></tr>`;
      }
      body += `<tr class="${r.avg ? "avg" : ""}"><td>${r.task}</td>` +
        r.v.map((v, i) => `<td class="${cols[i].ours ? "ours" : ""}">${v.toFixed(1)}</td>`).join("") + "</tr>";
    });
    t.innerHTML = `<thead>${h1}${h2}</thead><tbody>${body}</tbody>`;
  })();

  function onVisible(node, fn) {
    if (!("IntersectionObserver" in window)) return fn();
    const io = new IntersectionObserver((es) => {
      if (es[0].isIntersecting) { fn(); io.disconnect(); }
    }, { threshold: 0.3 });
    io.observe(node);
  }
})();
