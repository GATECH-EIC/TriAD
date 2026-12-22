"""GPU check (not a unit test): batched TriAD draft == batch-one draft, per request row.

usage: python tests/gpu_batched_check.py BASE_DIR TRIAD_DIR
Builds a BatchedKV with B=3 rows of real target KV (three different prompts / lengths), runs
triad_draft_batched once, and compares each row with the batch-one TriADDraft forward on that
row's cache slice. Prints max |logit diff| and argmax agreement; exits 1 on mismatch.
"""

import sys

import torch
from transformers import AutoModelForCausalLM

from triad_eval.batched import BatchedKV, triad_draft_batched
from triad_eval.cache import make_cache
from triad_eval.triad import TriADDraft


@torch.inference_mode()
def main():
    base, draft = sys.argv[1], sys.argv[2]
    target = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16, attn_implementation="sdpa",
                                                  local_files_only=True).cuda().eval()
    drafter = TriADDraft(target, draft).eval()
    g = torch.Generator().manual_seed(0)
    lengths = [37, 300, 129]
    B, Q, bucket = len(lengths), 16, 512
    kv = BatchedKV(target.config, B, 1024, device="cuda", dtype=torch.bfloat16)
    for r, n in enumerate(lengths):
        ids = torch.randint(0, 150000, (1, n), generator=g).cuda()
        cache = make_cache(target.config)
        target(ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
        kv.adopt(r, cache, n)
    start = torch.tensor(lengths, device="cuda")
    width = torch.tensor([16, 16, 9], device="cuda")
    anchor = torch.randint(0, 150000, (B,), generator=g).cuda()
    off = torch.arange(Q, device="cuda")
    ids = torch.where(off[None] == 0, anchor[:, None], drafter.mask_token_id)
    batched = triad_draft_batched(drafter, ids, start[:, None] + off, kv.storage, start, bucket, width)
    ok = True
    for r in range(B):
        one = drafter(ids[r : r + 1], (start[r] + off)[None], kv.storage[:, :, r : r + 1],
                      start[r], bucket, width[r])
        w = int(width[r]) - 1
        diff = (batched[r, :w].float() - one[0, :w].float()).abs().max().item()
        agree = (batched[r, :w].argmax(-1) == one[0, :w].argmax(-1)).float().mean().item()
        print(f"row {r}: len {lengths[r]} width {int(width[r])}: max|diff| {diff:.4f} argmax agree {agree:.3f}")
        ok &= agree == 1.0 and diff < 0.5
    print("BATCHED_DRAFT_CHECK", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
