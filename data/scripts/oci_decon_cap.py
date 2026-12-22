#!/usr/bin/env python3
"""Plan F step 2: extra HumanEval/MBPP decontamination of exporter-filtered OCI rows, then cap.
Drops a row if its first user turn (a) shares a word 10-gram with any HumanEval prompt or MBPP problem text, or
(b) mentions a distinctive HumanEval entry point / MBPP function name (contains '_' and >= 10 chars) as a whole word.
Then keeps a seeded random sample of at most CAP rows (original order preserved).
Usage: oci_decon_cap.py IN_JSONL OUT_JSONL HUMANEVAL_Q_JSONL MBPP_Q_JSONL CAP SEED"""
import json, re, sys, random
from collections import Counter
from datasets import load_dataset
inp, out, he_q, mbpp_q, cap, seed = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), int(sys.argv[6])
W = re.compile(r"\w+")
def grams(t, n=10):
    w = W.findall(t.lower()); return {" ".join(w[i:i+n]) for i in range(len(w) - n + 1)}
idx = set(); names = set()
for f in (he_q, mbpp_q):
    for line in open(f):
        q = json.loads(line)["question"]; idx |= grams(q)
        if "humaneval" in f:
            d = re.findall(r"def (\w+)\(", q)
            if d: names.add(d[-1])
mb = load_dataset("google-research-datasets/mbpp", "full")
for sp in mb.values():
    for r in sp:
        m = re.search(r"def (\w+)\(", r["code"])
        if m: names.add(m.group(1))
dist = sorted(n for n in names if "_" in n and len(n) >= 10)
name_re = re.compile(r"\b(" + "|".join(map(re.escape, dist)) + r")\b")
print(f"index: {len(idx):,} 10-grams; {len(names)} function names, {len(dist)} distinctive", flush=True)
def user(conv):
    for m in conv:
        if m.get("role") == "user": return m.get("content") or ""
    return ""
keep = []; st = Counter(); ex = {"ngram": [], "name": []}
for line in open(inp):
    r = json.loads(line); u = user(r.get("messages") or r.get("conversations")); st["in"] += 1
    if grams(u) & idx:
        st["drop_ngram10"] += 1; len(ex["ngram"]) < 5 and ex["ngram"].append(u[:200]); continue
    m = name_re.search(u)
    if m:
        st["drop_name"] += 1; st["name:" + m.group(1)] += 0; len(ex["name"]) < 8 and ex["name"].append((m.group(1), u[:150])); continue
    keep.append(line)
st["after_decon"] = len(keep)
if len(keep) > cap:
    sel = sorted(random.Random(seed).sample(range(len(keep)), cap)); keep = [keep[i] for i in sel]
st["out"] = len(keep)
with open(out + ".part", "w") as f: f.writelines(keep)
import os; os.rename(out + ".part", out)
print(json.dumps({k: v for k, v in st.items() if not k.startswith("name:")}, indent=1))
print(json.dumps(ex, indent=1, ensure_ascii=False))
