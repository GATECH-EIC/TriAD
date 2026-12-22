"""Merge separately packed datasets into one dataset directory by hard-linking their Arrow shards.

The stage-1 dataset is three packed parts (math/code base set, OpenCodeInstruct code, PerfectBlend chat) merged
in this order, with shard prefixes data / oci / chat.  Shards are linked, not copied or re-tokenized.

Usage: python merge_packed.py OUTPUT_DIR data=PACKED_DIR oci=PACKED_DIR chat=PACKED_DIR
"""
import hashlib, json, os, shutil, sys
import pyarrow as pa


def canonical(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()


def rows(path):
    with pa.memory_map(path) as src:
        try:
            return pa.ipc.open_stream(src).read_all().num_rows
        except Exception:
            return pa.ipc.open_file(src).read_all().num_rows


def main():
    out, parts = sys.argv[1], [a.split("=", 1) for a in sys.argv[2:]]
    os.makedirs(out, exist_ok=False)
    files, total, counts = [], 0, {}
    for prefix, src in parts:
        shards = [x["filename"] for x in json.load(open(f"{src}/state.json"))["_data_files"]]
        for i, name in enumerate(shards):
            new = f"{prefix}-{i:05d}-of-{len(shards):05d}.arrow"
            os.link(f"{src}/{name}", f"{out}/{new}")
            n = rows(f"{src}/{name}"); total += n; counts[prefix] = counts.get(prefix, 0) + n
            files.append({"filename": new})
    first = parts[0][1]
    state = json.load(open(f"{first}/state.json")); state["_data_files"] = files
    json.dump(state, open(f"{out}/state.json", "w"), indent=2)
    shutil.copy(f"{first}/dataset_info.json", f"{out}/dataset_info.json")
    manifest = json.load(open(f"{first}/fast_dllm_preprocessed_manifest.json"))
    manifest["dataset"]["num_rows"] = total
    manifest["source_path"] = " + ".join(f"{p}:{s}" for p, s in parts)
    payload = canonical(manifest)  # the trainer checks _SUCCESS against the sha256 of these exact bytes
    open(f"{out}/fast_dllm_preprocessed_manifest.json", "wb").write(payload)
    open(f"{out}/_SUCCESS", "wb").write(canonical({"artifact_type": manifest["artifact_type"],
                                                   "format_version": manifest["format_version"],
                                                   "manifest_sha256": hashlib.sha256(payload).hexdigest()}))
    print("rows", total, counts)


if __name__ == "__main__":
    main()
