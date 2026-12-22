// Animated diagram of one layer pair: attention-only layer l, full layer l+1.
(function () {
  const wrap = document.getElementById("pair-svg-wrap");
  if (!wrap) return;

  const sub = (base, s) => `${base}<tspan class="sub-t" dy="4" font-size="10">${s}</tspan>`;
  const spine = "M250,26 V150 V168 H150 V236 H250 V370 V500 V552";

  wrap.innerHTML = `
<svg viewBox="0 0 430 580" role="img" aria-label="Layer pair: layer l runs attention only and skips its FFN; layer l+1 runs attention and FFN. Each attention reads AR KV of its own layer.">
  <defs>
    <marker id="arr" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto">
      <path d="M0,0 L8,4 L0,8 z" fill="#08519b"/>
    </marker>
    <marker id="arr-k" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto">
      <path d="M0,0 L8,4 L0,8 z" fill="#3182bd"/>
    </marker>
  </defs>

  <!-- layer frames -->
  <rect class="dg-frame" x="118" y="52" width="292" height="200" rx="12"/>
  <text class="dg-m" x="132" y="72">LAYER ℓ · NO FFN</text>
  <rect class="dg-frame" x="118" y="272" width="292" height="252" rx="12"/>
  <text class="dg-m" x="132" y="292">LAYER ℓ+1 · FULL</text>

  <!-- residual connections -->
  <path class="dg-line" d="M250,40 H372 V150 H263" marker-end="url(#arr)"/>
  <path class="dg-line" d="M250,256 H372 V370 H263" marker-end="url(#arr)"/>
  <path class="dg-line" d="M250,386 H372 V500 H263" marker-end="url(#arr)"/>

  <!-- main stream -->
  <path class="dg-line" d="${spine}" id="pair-spine"/>
  <path class="dg-bypass" d="M250,168 V236"/>

  <!-- context KV reads -->
  <rect class="dg-kv" x="14" y="80" width="92" height="36" rx="6"/>
  <text class="dg-t dark" x="60" y="103" text-anchor="middle">AR KV ℓ</text>
  <path class="dg-read" d="M106,98 H188" marker-end="url(#arr-k)"/>
  <rect class="dg-kv" x="14" y="300" width="92" height="36" rx="6"/>
  <text class="dg-t dark" x="60" y="323" text-anchor="middle">AR KV ℓ+1</text>
  <path class="dg-read" d="M106,318 H188" marker-end="url(#arr-k)"/>

  <!-- layer l -->
  <rect class="dg-attn" x="190" y="80" width="120" height="36" rx="7" id="pb-a1"/>
  <text class="dg-t" x="250" y="103" text-anchor="middle">Attention</text>
  <circle class="dg-plus" cx="250" cy="150" r="11"/><text class="dg-t dark" x="250" y="155" text-anchor="middle">+</text>
  <rect class="dg-skip" x="190" y="184" width="120" height="36" rx="7"/>
  <text class="dg-t skip" x="250" y="207" text-anchor="middle">FFN</text>
  <text class="dg-m" x="318" y="207">skipped</text>

  <!-- layer l+1 -->
  <rect class="dg-attn" x="190" y="300" width="120" height="36" rx="7" id="pb-a2"/>
  <text class="dg-t" x="250" y="323" text-anchor="middle">Attention</text>
  <circle class="dg-plus" cx="250" cy="370" r="11"/><text class="dg-t dark" x="250" y="375" text-anchor="middle">+</text>
  <rect class="dg-norm" x="200" y="402" width="100" height="28" rx="6"/>
  <text class="dg-t dark" x="250" y="421" text-anchor="middle" font-size="12">RMSNorm</text>
  <rect class="dg-mlp" x="190" y="442" width="120" height="36" rx="7" id="pb-m2"/>
  <text class="dg-t" x="250" y="465" text-anchor="middle">FFN</text>
  <circle class="dg-plus" cx="250" cy="500" r="11"/><text class="dg-t dark" x="250" y="505" text-anchor="middle">+</text>

  <!-- variables -->
  <text class="dg-v" x="262" y="24">h</text>
  <text class="dg-v" x="240" y="262" text-anchor="end">${sub("u", "ℓ")}</text>
  <text class="dg-v" x="240" y="394" text-anchor="end">${sub("u", "ℓ+1")}</text>
  <text class="dg-v" x="262" y="566">h′</text>

  <!-- moving token state -->
  <circle r="6" class="dg-flow">
    <animateMotion dur="5.5s" repeatCount="indefinite" path="${spine}" keyPoints="0;1" keyTimes="0;1" calcMode="linear"/>
  </circle>
  <circle r="4" fill="#3182bd" opacity="0">
    <animateMotion dur="5.5s" repeatCount="indefinite" path="M106,98 H188" keyPoints="0;1;1" keyTimes="0;.09;1" calcMode="linear"/>
    <animate attributeName="opacity" values="0;1;1;0;0" keyTimes="0;.01;.09;.11;1" dur="5.5s" repeatCount="indefinite"/>
  </circle>
  <circle r="4" fill="#3182bd" opacity="0">
    <animateMotion dur="5.5s" repeatCount="indefinite" path="M106,318 H188" keyPoints="0;0;1;1" keyTimes="0;.56;.67;1" calcMode="linear"/>
    <animate attributeName="opacity" values="0;0;1;1;0;0" keyTimes="0;.56;.58;.67;.69;1" dur="5.5s" repeatCount="indefinite"/>
  </circle>
</svg>`;
})();
