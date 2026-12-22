#!/usr/bin/env python3
"""Split the released conversations (parquet) into the JSONL parts that data/pack.sh packs.

    python data/scripts/split_conversations.py data/conversations [--dataset HUB_ID_OR_LOCAL_DIR]

Writes, in dataset order:
    base_and_perfectblend_mathcode.jsonl   base set + PerfectBlend math/code        (stage 1, "data")
    opencodeinstruct.jsonl                 OpenCodeInstruct code                    (stage 1, "oci")
    perfectblend_chat.jsonl                PerfectBlend chat                        (stage 1, "chat")
    base_code.jsonl                        code rows of the base set, a second copy (stage 2)
"""
import argparse, collections, json
from pathlib import Path

import pyarrow.parquet as pq

REPO = "GaTech-EIC/Qwen3-8B-TriAD-Dataset"
DATA, OCI, CHAT, CODE = ("base_and_perfectblend_mathcode.jsonl", "opencodeinstruct.jsonl",
                         "perfectblend_chat.jsonl", "base_code.jsonl")
PARTS = {
    "nemotron_v2_math": (DATA,), "nemotron_v2_stem": (DATA,), "nemotron_v2_chat": (DATA,),
    "nemotron_v2_code": (DATA, CODE), "evol_codealpaca_v1": (DATA, CODE),
    "perfectblend_metamath": (DATA,), "perfectblend_orcamath": (DATA,),
    "perfectblend_ultrainteract_math": (DATA,), "perfectblend_ultrainteract_code": (DATA,),
    "opencodeinstruct_generic": (OCI,),
    "perfectblend_ultrachat": (CHAT,), "perfectblend_lmsys_arena": (CHAT,), "perfectblend_autoif": (CHAT,),
}
COLUMNS = ["uuid", "source", "category", "messages"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("output_dir", type=Path)
    p.add_argument("--dataset", default=REPO, help="Hub dataset id, or a local copy of it")
    p.add_argument("--revision")
    a = p.parse_args()
    root = Path(a.dataset)
    if not root.is_dir():
        from huggingface_hub import snapshot_download
        root = Path(snapshot_download(a.dataset, repo_type="dataset", revision=a.revision,
                                      allow_patterns="data/*.parquet"))
    shards = sorted(root.glob("data/train-*.parquet"))
    if not shards:
        raise SystemExit(f"no data/train-*.parquet under {root}")
    a.output_dir.mkdir(parents=True, exist_ok=True)
    names = (DATA, OCI, CHAT, CODE)
    existing = [n for n in names if (a.output_dir / n).exists()]
    if existing:
        raise SystemExit(f"refusing to overwrite {existing} in {a.output_dir}")
    counts = collections.Counter()
    # write to .part files, so an interrupted run does not leave complete-looking parts
    files = {n: open(a.output_dir / (n + ".part"), "w", encoding="utf-8") for n in names}
    for shard in shards:
        for batch in pq.ParquetFile(shard).iter_batches(batch_size=2000, columns=COLUMNS):
            for row in batch.to_pylist():
                if row["source"] not in PARTS:
                    raise SystemExit(f"unknown source {row['source']!r}")
                line = json.dumps(row, ensure_ascii=False) + "\n"
                for name in PARTS[row["source"]]:
                    files[name].write(line); counts[name] += 1
    for name, f in files.items():
        f.close()
        (a.output_dir / (name + ".part")).rename(a.output_dir / name)
        print(f"{counts[name]:>9,}  {a.output_dir / name}")


if __name__ == "__main__":
    main()
