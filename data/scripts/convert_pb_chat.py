#!/usr/bin/env python3
"""PerfectBlend (Qwen3-8B regen) chat / instruction-following rows -> exporter rollout format (FIRST TURN ONLY).
Kept sources (mapped through mlabonne/open-perfectblend row index = regen id, as in convert_pb_mathcode.py):
  ultrachat_200k_sft -> perfectblend_ultrachat, lmsys-arena-human-preference-55k -> perfectblend_lmsys_arena,
  AutoIF-instruct-61k -> perfectblend_autoif.   (ultrafeedback and everything math/code are skipped.)
Multi-turn rows are cut to [system?, user, assistant] so the later user turns (written against ChatGPT's answers)
are not paired with Qwen3-8B's regenerated answers.
Usage: convert_pb_chat.py REGEN_JSONL OUT_JSONL"""
import json, os, sys
from collections import Counter
from datasets import load_dataset
KEEP = {"mlabonne/ultrachat_200k_sft": "perfectblend_ultrachat",
        "mlabonne/lmsys-arena-human-preference-55k-sharegpt": "perfectblend_lmsys_arena",
        "Post-training-Data-Flywheel/AutoIF-instruct-61k": "perfectblend_autoif"}
def role(m): return m.get("role") or {"human": "user", "gpt": "assistant", "system": "system"}.get(m.get("from"))
def text(m): return (m.get("content") if "content" in m else m.get("value")) or ""
def first_user(conv): return next((text(m) for m in conv if role(m) == "user"), "")
ds = load_dataset("mlabonne/open-perfectblend", split="train", keep_in_memory=True); src = ds["source"]
st = Counter(); mismatch = 0
with open(sys.argv[1]) as fin, open(sys.argv[2] + ".part", "w") as fout:
    for line in fin:
        r = json.loads(line); i = r["id"]; s = src[i]; st["in:" + s] += 1
        if s not in KEEP or r.get("status") != "success": continue
        conv = r["conversations"]
        if st["checked"] < 3000:
            st["checked"] += 1; mismatch += first_user(ds[i]["conversations"]).strip() != first_user(conv).strip()
        out, seen_user = [], False
        for m in conv:
            rl = role(m)
            if rl == "system" and not seen_user: out.append({"role": "system", "content": text(m)}); continue
            if rl == "user" and not seen_user: out.append({"role": "user", "content": text(m)}); seen_user = True; continue
            if rl == "assistant" and seen_user: out.append({"role": "assistant", "content": text(m)}); break
        if not (seen_user and out[-1]["role"] == "assistant" and out[-1]["content"].strip()): st["skip:no_first_turn"] += 1; continue
        st["multi_turn_cut:" + KEEP[s]] += sum(role(m) == "user" for m in conv) > 1
        st["out:" + KEEP[s]] += 1
        fout.write(json.dumps({"id": f"pb-{i}", "source_id": f"open-perfectblend-{i}", "source": KEEP[s], "conversations": out}, ensure_ascii=False) + "\n")
os.rename(sys.argv[2] + ".part", sys.argv[2]); st["first_user_mismatch_of_checked"] = mismatch
print(json.dumps(st, indent=1))
if mismatch > 30: sys.exit("id -> source mapping looks wrong")
