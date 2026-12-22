# Build the "medium" mix dataset dir from existing tokenized shards via hard links (no re-tokenization).
# data: 22 of 31 shards; v2code: all new shards x1; oci: 4 shards x1.5 (6); chat: 6 shards x1.5 (9).
# Usage: python build_stage2_mix.py STAGE1_PACKED_DIR V2CODE_PACKED_DIR OUTPUT_DIR
import hashlib, json, os, sys, shutil, pyarrow as pa
G, C, OUT = sys.argv[1:4]
FP = "planmmid20261207"
os.makedirs(OUT, exist_ok=False)
def rows(p):
    with pa.memory_map(p) as src:
        try: return pa.ipc.open_stream(src).read_all().num_rows
        except Exception: return pa.ipc.open_file(src).read_all().num_rows
plan = []  # (src_path, new_name)
drop = {round(i * 31 / 9 + 1.7) for i in range(9)}  # 9 evenly spaced data shards left out
assert len(drop) == 9, drop
for i in range(31):
    if i not in drop: plan.append((f"{G}/data-{i:05d}-of-00031.arrow", f"data-{i:05d}-of-00031.arrow"))
cstate = json.load(open(f"{C}/state.json"))
for x in cstate["_data_files"]:
    plan.append((f"{C}/{x['filename']}", "v2code-" + x["filename"]))
for i in range(4): plan.append((f"{G}/oci-{i:05d}-of-00004.arrow", f"oci-{i:05d}-of-00004.arrow"))
for i in range(2): plan.append((f"{G}/oci-{i:05d}-of-00004.arrow", f"ocidup-{i:05d}-of-00004.arrow"))
for i in range(6): plan.append((f"{G}/chat-{i:05d}-of-00006.arrow", f"chat-{i:05d}-of-00006.arrow"))
for i in (0, 2, 4): plan.append((f"{G}/chat-{i:05d}-of-00006.arrow", f"chatdup-{i:05d}-of-00006.arrow"))
total = 0; counts = {}
for src, name in plan:
    os.link(src, f"{OUT}/{name}")
    n = rows(src); total += n
    k = name.split("-")[0]; counts[k] = counts.get(k, 0) + n
state = json.load(open(f"{G}/state.json"))
state["_data_files"] = [{"filename": name} for _, name in plan]
state["_fingerprint"] = FP
json.dump(state, open(f"{OUT}/state.json", "w"), indent=2)
shutil.copy(f"{G}/dataset_info.json", f"{OUT}/dataset_info.json")
man = json.load(open(f"{G}/fast_dllm_preprocessed_manifest.json"))
man["dataset"]["num_rows"] = total
man["dataset"]["fingerprint"] = FP
man["source_path"] = ("plan M (medium mix, 2026-12-07): G data shards 22/31 (dropped " + str(sorted(drop)) +
    ") + v2 code re-tokenized x1 (planc_raw/planm_v2code.jsonl) + OCI shards x1.5 + PerfectBlend chat shards x1.5; arrow shards hard-linked")
payload = (json.dumps(man, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()
open(f"{OUT}/fast_dllm_preprocessed_manifest.json", "wb").write(payload)  # _SUCCESS holds the sha256 of these bytes
open(f"{OUT}/_SUCCESS", "wb").write((json.dumps({"artifact_type": man["artifact_type"], "format_version": man["format_version"],
    "manifest_sha256": hashlib.sha256(payload).hexdigest()}, sort_keys=True, indent=2) + "\n").encode())
print("dropped data shards", sorted(drop)); print("rows", total, counts)
