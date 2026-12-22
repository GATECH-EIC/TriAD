#!/usr/bin/env python3
"""Plan G step 3: extra decontamination of the exporter-filtered chat rows against MT-Bench (both turns) and IFEval
(word 10-gram on the user prompt), then a character budget so chat ends at <= TARGET share of the final G mixture.
Only perfectblend_ultrachat is subsampled (seeded) if the budget is exceeded; lmsys-arena and AutoIF are kept whole.
Usage: chat_decon_cap.py IN_JSONL OUT_JSONL F_MANIFEST_JSON TARGET_SHARE SEED EVAL_JSONL..."""
import json, re, sys, random, collections
inp, out, fman, target, seed = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), int(sys.argv[5]); evals = sys.argv[6:]
def grams(t, n=10):
    w = re.findall(r"\w+", t.lower()); return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}
idx = set()
for f in evals:
    for l in open(f): idx |= grams(json.loads(l)["question"])
def msgs(r): return r.get("messages") or r.get("conversations")
def user(r): return next((m.get("content") or "" for m in msgs(r) if m.get("role") == "user"), "")
def chars(r): return sum(len(m.get("content") or "") for m in msgs(r))
st = collections.Counter(); rows = []; ex = []
for l in open(inp):
    r = json.loads(l); s = r["source"]; st["in:" + s] += 1
    if grams(user(r)) & idx:
        st["drop_10gram:" + s] += 1; len(ex) < 6 and ex.append((s, user(r)[:200])); continue
    rows.append((s, chars(r), l))
F = json.load(open(fman)); fc = F["chars"]; f_total = sum(fc.values()); f_chat = fc.get("chat", 0)
budget = (target * f_total - f_chat) / (1 - target)
tot = sum(c for _, c, _ in rows); st["chat_chars_before_cap"] = tot; st["budget_chars"] = int(budget)
if tot > budget:
    other = sum(c for s, c, _ in rows if s != "perfectblend_ultrachat"); uc = [x for x in rows if x[0] == "perfectblend_ultrachat"]
    keep_frac = max(0.0, (budget - other) / max(1, sum(c for _, c, _ in uc)))
    rng = random.Random(seed); rng.shuffle(uc); acc = 0; kept = []
    for x in uc:
        if acc + x[1] > budget - other: break
        kept.append(x); acc += x[1]
    keep_ids = {id(x) for x in kept}
    rows = [x for x in rows if x[0] != "perfectblend_ultrachat" or id(x) in keep_ids]
    st["ultrachat_keep_fraction"] = round(keep_frac, 3)
    if other > budget: st["WARNING"] = "lmsys-arena + AutoIF alone exceed the chat budget; share will be above target"
with open(out + ".part", "w") as f:
    for s, c, l in rows: f.write(l); st["out:" + s] += 1; st["out_chars:" + s] += c
import os; os.rename(out + ".part", out)
new = sum(c for _, c, _ in rows); g_total = f_total + new
st["G_chat_share"] = round((f_chat + new) / g_total, 4)
st["G_shares"] = {k: round(v / g_total, 4) for k, v in (fc | {"chat": f_chat + new}).items()}
print(json.dumps(st, indent=1, ensure_ascii=False)); print(json.dumps(ex, indent=1, ensure_ascii=False))
