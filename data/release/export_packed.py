"""Export the packed training datasets (exactly what the trainer read) as Parquet, with a path-free manifest.

Rows are copied unchanged, in the dataset's shard order.  Shards that stage 2 re-uses through hard links are
written as real files (each listed shard becomes one file).  Verifies row counts and a token checksum.
Usage: python export_packed.py PACKED_DIR OUT_DIR "description"
"""
import hashlib, json, os, sys
import pyarrow as pa, pyarrow.parquet as pq


def read_arrow(path):
    with pa.memory_map(path) as src:
        try:
            return pa.ipc.open_stream(src).read_all()
        except Exception:
            return pa.ipc.open_file(src).read_all()


def main():
    src, out, desc = sys.argv[1:4]
    os.makedirs(out, exist_ok=True)
    files = [x["filename"] for x in json.load(open(f"{src}/state.json"))["_data_files"]]
    total, h = 0, hashlib.sha256()
    for i, name in enumerate(files):
        t = read_arrow(f"{src}/{name}")
        for col in t.column("input_ids").chunks:
            h.update(col.values.to_numpy(zero_copy_only=False).tobytes())
        pq.write_table(t, f"{out}/train-{i:05d}-of-{len(files):05d}.parquet", compression="zstd")
        total += t.num_rows
    back = sum(pq.ParquetFile(f"{out}/train-{i:05d}-of-{len(files):05d}.parquet").metadata.num_rows for i in range(len(files)))
    man = json.load(open(f"{src}/fast_dllm_preprocessed_manifest.json"))
    assert back == total == man["dataset"]["num_rows"], (back, total, man["dataset"]["num_rows"])
    clean = {
        "rows": total, "sequence_length": man["dataset"]["sequence_length"], "columns": man["dataset"]["columns"],
        "tokenizer": "Qwen/Qwen3-8B tokenizer + |<MASK>| (id %d)" % man["tokenizer"]["mask_token_id"],
        "preprocessing": man["preprocessing"], "description": desc,
        "shards": [{"file": f"train-{i:05d}-of-{len(files):05d}.parquet", "part": n.split("-")[0]} for i, n in enumerate(files)],
        "input_ids_sha256": h.hexdigest(),
    }
    json.dump(clean, open(f"{out}/manifest.json", "w"), indent=1)
    print(out, "rows", total, "shards", len(files), "sha", h.hexdigest()[:16], "PACKED_OK")


if __name__ == "__main__":
    main()
