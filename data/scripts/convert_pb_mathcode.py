#!/usr/bin/env python3
"""PerfectBlend (Qwen3-8B regen) math+code rows -> exporter rollout format.

Source of each regenerated row is recovered from mlabonne/open-perfectblend via its row index (DeepSpec's
download_and_split assigns id = original index).  The first user turn is checked against the original row.
Kept: MetaMathQA, orca-math (math) and UltraInteract_sft (code if the prompt asks for code, else math).
Dropped: evol-codealpaca (same prompts as v2 evol), chat/instruction sources, rows with status != success.
Usage: convert_pb_mathcode.py REGEN_JSONL OUT_JSONL
"""
import json, sys
from collections import Counter
from datasets import load_dataset

KEEP = {"meta-math/MetaMathQA": "perfectblend_metamath", "HuggingFaceH4/orca-math-word-problems-200k": "perfectblend_orcamath",
        "openbmb/UltraInteract_sft": "perfectblend_ultrainteract"}

def first_user(conv):
    for m in conv:
        role = m.get("role") or {"human": "user", "gpt": "assistant"}.get(m.get("from"))
        if role == "user":
            return (m.get("content") if "content" in m else m.get("value")) or ""
    return ""

ds = load_dataset("mlabonne/open-perfectblend", split="train", keep_in_memory=True)
src = ds["source"]
stats = Counter(); mismatch = 0
with open(sys.argv[1]) as fin, open(sys.argv[2] + ".part", "w") as fout:
    for line in fin:
        r = json.loads(line)
        i = r["id"]; s = src[i]
        stats["in:" + s] += 1
        if s not in KEEP or r.get("status") != "success":
            continue
        conv = r["conversations"]
        if stats["checked"] < 2000:
            stats["checked"] += 1
            if first_user(ds[i]["conversations"]).strip() != first_user(conv).strip():
                mismatch += 1
        name = KEEP[s]
        if name == "perfectblend_ultrainteract":
            u = first_user(conv)
            name += "_code" if ("Write Python code" in u or "python code" in u.lower()) else "_math"
        stats["out:" + name] += 1
        fout.write(json.dumps({"id": f"pb-{i}", "source_id": f"open-perfectblend-{i}", "source": name,
                               "conversations": conv}, ensure_ascii=False) + "\n")
import os; os.rename(sys.argv[2] + ".part", sys.argv[2])
stats["first_user_mismatch_of_checked"] = mismatch
print(json.dumps(stats, indent=1))
if mismatch > 20: sys.exit("id -> source mapping looks wrong")
