// All numbers shown on the page live here, copied from the current TriAD draft
// (Overleaf, Dec 2026). Update this file when the H200 reruns finish.
window.TRIAD = {
  headline: {
    speedupT0: 5.47,      // Table 2, 7-task average, T = 0, H200, batch size 1
    tauT0: 7.88,
    speedupT1: 4.38,
    tauT1: 6.45,
    arAvg: 73.5,          // Table 1, 8-benchmark average (AR and self-spec modes)
    diffAvg: 70.7,        // Table 1, standalone diffusion
    adaptTokensB: 15.7,   // shallow-draft training tokens (Stage 1 + Stage 2)
    nemotronTokensB: 300,
    trainableM: 289.7,    // final 16-layer draft
    dflashParamsB: 1.05,
    draftMsTriad: 1.82,   // Table 3, draft forward pass, CUDA graphs, H200, BF16, batch size 1
    draftMsNemotron: 5.97,
    tauGsm8kTriad: 9.51,
    tauGsm8kNemotron: 5.89, // Nemotron's reported linear self-speculation with LoRA
    mlpShare: 78.3,       // FFN share of attention + FFN projection weights per layer
    weightSaving: 39.1    // vs. eight pairs of full decoder layers
  },

  // Table 7 (appendix): training-free SVD projection, average of 4 tasks.
  svdRanks: [64, 128, 256, 512, 1024, 2048],
  svdProjection: [
    { name: "Fast-dLLM v2 1.5B", kind: "instruct", avg: [34.1, 40.1, 43.1, 46.4, 47.5, 49.0], full: 48.0 },
    { name: "Fast-dLLM v2 7B",   kind: "instruct", avg: [58.4, 62.9, 66.7, 65.1, 68.1, 67.6], full: 66.8 },
    { name: "OPDLM 8B",          kind: "instruct", avg: [59.3, 63.0, 64.5, 65.4, 66.1, 67.2], full: 66.0 },
    { name: "Dream-Base 7B",     kind: "base",     avg: [0.0, 0.0, 0.0, 0.4, 1.4, 26.9],      full: 55.2 },
    { name: "Efficient-DLM 4B",  kind: "base",     avg: [1.3, 9.3, 23.4, 43.2, 60.6, 61.5],    full: 63.5 },
    { name: "Efficient-DLM 8B",  kind: "base",     avg: [0.1, 0.2, 0.6, 7.1, 32.3, 62.3],      full: 66.0 }
  ],

  // Table 8: rank-128 SVD projection before / after refinement on 0.3B tokens.
  svdRefinement: [
    { model: "Dream-7B-Base", tasks: [
      { task: "GSM8K", svd: 0.0, refined: 73.8, full: 74.8 },
      { task: "MATH-500", svd: 0.0, refined: 32.0, full: 32.9 },
      { task: "HumanEval", svd: 0.0, refined: 55.5, full: 56.7 },
      { task: "MBPP", svd: 0.0, refined: 55.0, full: 56.2 } ] },
    { model: "Efficient-DLM 8B", tasks: [
      { task: "GSM8K", svd: 0.7, refined: 85.1, full: 86.4 },
      { task: "MATH-500", svd: 0.0, refined: 49.0, full: 51.2 },
      { task: "HumanEval", svd: 0.0, refined: 62.8, full: 65.9 },
      { task: "MBPP", svd: 0.0, refined: 58.2, full: 60.6 } ] }
  ],

  // Table 2: decode-phase speedup over AR and acceptance length tau.
  speedTasks: ["GSM8K", "MATH-500", "AIME25", "HumanEval", "MBPP", "LCB", "MT-Bench", "Avg."],
  speed: {
    T0: {
      "EAGLE-3": { speedup: [2.21, 1.98, 2.00, 2.16, 1.85, 1.68, 1.69, 1.94], tau: [3.26, 3.11, 3.10, 3.23, 2.88, 2.75, 2.86, 3.03] },
      "DFlash":  { speedup: [5.11, 5.85, 5.32, 5.16, 4.44, 4.92, 2.45, 4.75], tau: [6.41, 7.98, 7.04, 6.51, 5.90, 6.99, 4.21, 6.43] },
      "TriAD":   { speedup: [6.89, 6.64, 5.38, 5.66, 5.18, 5.73, 2.82, 5.47], tau: [9.51, 9.45, 8.23, 7.59, 6.80, 8.44, 5.14, 7.88] }
    },
    T1: {
      "EAGLE-3": { speedup: [1.99, 1.81, 1.63, 1.93, 1.78, 1.60, 1.63, 1.77], tau: [3.17, 2.91, 2.72, 3.09, 2.82, 2.62, 2.72, 2.86] },
      "DFlash":  { speedup: [4.46, 4.44, 3.14, 4.01, 3.68, 4.42, 2.26, 3.77], tau: [6.00, 6.43, 4.72, 5.51, 5.07, 6.67, 3.79, 5.46] },
      "TriAD":   { speedup: [5.79, 4.95, 3.34, 4.24, 4.47, 5.35, 2.51, 4.38], tau: [8.12, 7.44, 5.31, 6.06, 5.90, 7.92, 4.41, 6.45] }
    }
  },

  // Table 1: generation quality (%).
  qualityCols: [
    { model: "Qwen3-8B", mode: "AR" },
    { model: "Nemotron-Labs-Diffusion-8B", mode: "AR" },
    { model: "Nemotron-Labs-Diffusion-8B", mode: "Diff." },
    { model: "Nemotron-Labs-Diffusion-8B", mode: "Self-Spec" },
    { model: "Dream-7B-Instruct", mode: "Diff." },
    { model: "SDAR-8B-Chat", mode: "Diff.¹" },
    { model: "SDAR-8B-Chat", mode: "Diff.²" },
    { model: "TriAD-8B", mode: "AR", ours: true },
    { model: "TriAD-8B", mode: "Diff.", ours: true },
    { model: "TriAD-8B", mode: "Self-Spec", ours: true }
  ],
  quality: [
    { group: "Knowledge & reasoning", task: "MMLU",      v: [79.5, 79.9, 78.7, 80.0, 67.0, 78.6, 78.8, 79.5, 77.3, 79.5] },
    { group: "Knowledge & reasoning", task: "GPQA",      v: [53.0, 44.4, 43.9, 44.3, 33.0, 40.2, 30.8, 53.0, 51.0, 53.0] },
    { group: "Instruction following", task: "IFEval",    v: [87.3, 68.7, 68.3, 71.0, 62.5, 61.4, 60.1, 87.3, 79.3, 87.3] },
    { group: "Coding",                task: "HumanEval", v: [82.3, 80.5, 78.7, 79.3, 55.5, 78.7, 79.3, 82.3, 78.1, 82.3] },
    { group: "Coding",                task: "MBPP",      v: [81.5, 85.2, 83.9, 85.2, 58.8, 72.0, 67.3, 81.5, 78.6, 81.5] },
    { group: "Math",                  task: "MATH-500",  v: [84.2, 88.0, 85.8, 88.8, 43.0, 78.6, 72.4, 84.2, 81.2, 84.2] },
    { group: "Math",                  task: "GSM8K",     v: [93.3, 94.0, 93.0, 94.2, 81.0, 91.3, 88.5, 93.3, 93.0, 93.3] },
    { group: "Math",                  task: "AIME25",    v: [26.7, 33.3, 26.7, 36.7, 3.3, 10.0, 3.3, 26.7, 26.7, 26.7] },
    { group: "", task: "Average", avg: true, v: [73.5, 71.8, 69.9, 72.4, 50.5, 63.9, 60.1, 73.5, 70.7, 73.5] }
  ]
};
