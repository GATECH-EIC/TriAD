// The AR vs TriAD decoding replay and the stat count-up. (The opening screen was removed; the page opens on the content.)
(function () {
  const TEXT = ("Mia buys 4 boxes of 12 pencils , so she has 4 × 12 = 48 pencils . " +
    "She gives 15 to her brother , leaving 48 − 15 = 33 . " +
    "She then splits them among 3 friends : 33 ÷ 3 = 11 each . Check : 3 × 11 = 33 , correct . " +
    "The final answer is 11 .").split(" ");
  // Tokens committed per verification round (accepted prefix + 1 verifier token).
  // Mean = 63 / 8 = 7.875, the measured average tau at T = 0 (7.88).
  const SCHEDULE = [9, 6, 10, 5, 8, 7, 8, 10];
  // One TriAD round costs 7.88 / 5.47 = 1.44 AR forward passes (measured averages).
  const ROUND_COST = 7.88 / 5.47;
  const STEP = 360; // ms per AR forward pass in the illustration
  const DECOYS = ["the", "and", "3", "pens", "is", "to", "5", "her", "each", "so", "gets", "+"];

  const $ = (id) => document.getElementById(id);
  const hero = $("hero");
  const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  function tok(text, cls) {
    const s = document.createElement("span");
    s.className = "tok " + cls;
    s.textContent = text;
    return s;
  }

  // ---------- race ----------
  let timers = [];
  let raceRun = 0;
  function later(fn, ms) { timers.push(setTimeout(fn, ms)); }
  function clearTimers() { timers.forEach(clearTimeout); timers = []; }

  function decoyFor(word) {
    let d = DECOYS[(word.length * 7 + word.charCodeAt(0)) % DECOYS.length];
    if (d === word) d = DECOYS[(DECOYS.indexOf(d) + 1) % DECOYS.length];
    return d;
  }

  function runRace() {
    clearTimers();
    raceRun++;
    const run = raceRun;
    const bodyAR = $("body-ar"), bodyT = $("body-triad"), draftRow = $("draft-row");
    const statAR = $("stat-ar"), statT = $("stat-triad"), result = $("race-result");
    bodyAR.innerHTML = ""; bodyT.innerHTML = ""; draftRow.innerHTML = ""; result.textContent = "";
    statAR.textContent = "0 passes · 0 tokens";
    statT.textContent = "0 rounds · 0 tokens";

    // AR lane: one token per forward pass.
    TEXT.forEach((w, i) => {
      later(() => {
        if (run !== raceRun) return;
        bodyAR.appendChild(tok(w, "ar in"));
        statAR.textContent = `${i + 1} passes · ${i + 1} tokens`;
        if (i === TEXT.length - 1) finish();
      }, (i + 1) * STEP);
    });

    // TriAD lane: draft 16, verify, commit accepted prefix + 1 verifier token.
    const R = ROUND_COST * STEP;
    let pos = 0;
    SCHEDULE.forEach((commit, r) => {
      const t0 = r * R + 120;
      const start = pos;
      const accepted = commit - 1; // drafts that match
      later(() => {
        if (run !== raceRun) return;
        draftRow.innerHTML = "";
        for (let k = 0; k < 16; k++) {
          const idx = start + k;
          let w = idx < TEXT.length ? TEXT[idx] : "·";
          if (k === accepted) w = decoyFor(TEXT[idx] || "");
          draftRow.appendChild(tok(w, "draft in"));
        }
      }, t0);
      later(() => {
        if (run !== raceRun) return;
        [...draftRow.children].forEach((c, k) => { c.className = "tok " + (k < accepted ? "ok" : "bad"); });
      }, t0 + 0.45 * R);
      later(() => {
        if (run !== raceRun) return;
        for (let k = 0; k < accepted; k++) bodyT.appendChild(tok(TEXT[start + k], "acc in"));
        bodyT.appendChild(tok(TEXT[start + accepted], "ver in"));
        [...draftRow.children].forEach((c) => c.classList.add("fade"));
        const done = start + commit;
        statT.textContent = `${r + 1} rounds · ${done} tokens · τ = ${(done / (r + 1)).toFixed(2)}`;
        if (r === SCHEDULE.length - 1) {
          result.textContent = `TriAD done after ${r + 1} rounds. AR still decoding…`;
          later(() => { if (run === raceRun) draftRow.innerHTML = ""; }, 400);
        }
      }, t0 + 0.8 * R);
      pos += commit;
    });

    function finish() {
      const arTime = TEXT.length;
      const triTime = SCHEDULE.length * ROUND_COST;
      result.textContent = `Identical text ✓  ·  ${(arTime / triTime).toFixed(2)}× faster in this replay`;
      later(() => { if (run !== raceRun) return; if (inView) runRace(); else raceWaiting = true; }, 5000);
    }
  }

  // Only animate the race while it is on screen. The animations above it come first, so the race (and the
  // stats beside it) wait until the panel scrolls into view; a race that ended off screen replays when the
  // panel comes back.
  let inView = true, raceWaiting = false, countWaiting = false;
  const racePanel = document.querySelector(".race-panel");
  const hasIO = "IntersectionObserver" in window && !!racePanel;
  if (hasIO) {
    new IntersectionObserver((es) => {
      inView = es[es.length - 1].isIntersecting;
      if (!inView || !hero.classList.contains("is-after")) return;
      if (countWaiting) { countWaiting = false; countUp(); }
      if (raceWaiting) { raceWaiting = false; runRace(); }
    }, { threshold: 0.2 }).observe(racePanel);
  }

  // ---------- stat count-up ----------
  function countUp() {
    document.querySelectorAll("[data-count]").forEach((el) => {
      const target = parseFloat(el.dataset.count);
      const dec = (el.dataset.count.split(".")[1] || "").length;
      const t0 = performance.now();
      const dur = reduce ? 1 : 1100;
      function frame(t) {
        const p = Math.min(1, (t - t0) / dur);
        const e = 1 - Math.pow(1 - p, 3);
        el.textContent = (target * e).toFixed(dec);
        if (p < 1) requestAnimationFrame(frame);
      }
      requestAnimationFrame(frame);
    });
  }

  // ---------- start ----------
  // The race and the stats wait until the race panel scrolls into view.
  $("race-replay").addEventListener("click", runRace);
  if (hasIO) { raceWaiting = true; countWaiting = true; } else { countUp(); runRace(); }

  window.TriADHero = { replay: runRace };
})();
