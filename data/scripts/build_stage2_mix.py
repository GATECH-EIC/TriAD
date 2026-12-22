"""Build the stage-2 dataset from packed shards by hard-linking them (no re-tokenization).

    python build_stage2_mix.py STAGE1_DIR BASE_CODE_DIR OUTPUT_DIR

STAGE1_DIR must come from merge_packed.py with the parts data / oci / chat.  The mix keeps 22/31 of the data
shards (the dropped ones are evenly spaced), adds BASE_CODE_DIR once, and uses the oci and chat shards 1.5 times.
All directories must be on one file system.
"""
import hashlib, json, os, shutil, sys
import pyarrow as pa

STAGE1, CODE, OUT = sys.argv[1:4]
FINGERPRINT = "triadstage2mix"


def shard_names(path):
    return [x["filename"] for x in json.load(open(f"{path}/state.json"))["_data_files"]]


def rows(path):
    with pa.memory_map(path) as src:
        try:
            return pa.ipc.open_stream(src).read_all().num_rows
        except Exception:
            return pa.ipc.open_file(src).read_all().num_rows


parts = {"data": [], "oci": [], "chat": []}
for name in shard_names(STAGE1):
    parts.setdefault(name.split("-")[0], []).append(name)
data, oci, chat = parts["data"], parts["oci"], parts["chat"]
if len(parts) != 3 or not (data and oci and chat):
    raise SystemExit(f"{STAGE1} needs data / oci / chat shards from merge_packed.py; found "
                     + str({k: len(v) for k, v in parts.items()})
                     + ". A dataset from fetch_packed.py is not split into parts and works for stage 1 only.")

n, n_drop = len(data), round(len(data) * 9 / 31)
drop = {min(round(i * n / n_drop + 1.7), n - 1) for i in range(n_drop)}
plan = [(f"{STAGE1}/{x}", x) for i, x in enumerate(data) if i not in drop]
plan += [(f"{CODE}/{x}", "v2code-" + x) for x in shard_names(CODE)]
plan += [(f"{STAGE1}/{x}", x) for x in oci]
plan += [(f"{STAGE1}/{x}", x.replace("oci-", "ocidup-", 1)) for x in oci[:len(oci) // 2]]
plan += [(f"{STAGE1}/{x}", x) for x in chat]
plan += [(f"{STAGE1}/{x}", x.replace("chat-", "chatdup-", 1)) for x in chat[::2][:len(chat) // 2]]

os.makedirs(OUT, exist_ok=False)
total, counts = 0, {}
for src, name in plan:
    os.link(src, f"{OUT}/{name}")
    k = name.split("-")[0]; r = rows(src); total += r; counts[k] = counts.get(k, 0) + r
state = json.load(open(f"{STAGE1}/state.json"))
state["_data_files"] = [{"filename": name} for _, name in plan]
state["_fingerprint"] = FINGERPRINT
json.dump(state, open(f"{OUT}/state.json", "w"), indent=2)
shutil.copy(f"{STAGE1}/dataset_info.json", f"{OUT}/dataset_info.json")
man = json.load(open(f"{STAGE1}/fast_dllm_preprocessed_manifest.json"))
man["dataset"]["num_rows"] = total
man["dataset"]["fingerprint"] = FINGERPRINT
man["source_path"] = (f"stage-2 mix: data shards {n - len(drop)}/{n} (dropped {sorted(drop)}) + base code x1"
                      " + OpenCodeInstruct x1.5 + PerfectBlend chat x1.5")
payload = (json.dumps(man, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()
open(f"{OUT}/fast_dllm_preprocessed_manifest.json", "wb").write(payload)  # _SUCCESS holds the sha256 of these bytes
open(f"{OUT}/_SUCCESS", "wb").write((json.dumps({"artifact_type": man["artifact_type"], "format_version": man["format_version"],
    "manifest_sha256": hashlib.sha256(payload).hexdigest()}, sort_keys=True, indent=2) + "\n").encode())
print("dropped data shards", sorted(drop)); print("rows", total, counts)
