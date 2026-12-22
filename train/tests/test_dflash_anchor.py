"""Small-model contract tests; no dataset or 8B weights are loaded."""
import os
os.environ.setdefault("FAST_DLLM_MOE_DISABLE_FLEX_ATTENTION", "1")
os.environ.setdefault("FAST_DLLM_MOE_DISABLE_TORCH_COMPILE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import sys, json, unittest, tempfile, importlib.util, types
from pathlib import Path
from unittest.mock import patch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "train_scripts"))
sys.path.insert(0, str(ROOT / "src"))
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from Fast_dLLM_v2_QwenDense.configuration import Fast_dLLM_QwenConfig
from Fast_dLLM_v2_QwenDense import modeling as m
torch.set_num_threads(2)


def tiny(pattern="dflash_anchor", anchors=2):
    torch.manual_seed(37)
    cfg = Fast_dLLM_QwenConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        max_position_embeddings=128, bd_size=8, mask_token_id=63,
        attention_dropout=0.0, qk_norm=True,
        draft_kv_reuse_training=True, draft_mask_pattern=pattern,
        draft_depth_set=[2], draft_layer_policy="uniform",
        draft_anchor_width=4, draft_num_anchors=anchors,
    )
    cfg._attn_implementation = "eager"
    model = get_peft_model(m.Fast_dLLM_QwenForCausalLM(cfg),
        LoraConfig(r=4,lora_alpha=8,target_modules=["q_proj","k_proj","v_proj","o_proj"],
                   lora_dropout=0.0,task_type="CAUSAL_LM"))
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_B" in name: p.normal_(0, 0.02)
    return model


def fixed_sampler(anchors):
    original = m.sample_dflash_anchor_blocks
    return patch.object(m, "sample_dflash_anchor_blocks",
                        side_effect=lambda *a, **kw: original(*a, **kw, anchor_positions=anchors))


class AnchorTests(unittest.TestCase):
    def test_layout_shift_and_boundary(self):
        ids = torch.arange(16).reshape(1,16)
        labels = ids.clone()
        labels[:, :3] = -100
        labels[:, 10:12] = -100
        x = m.sample_dflash_anchor_blocks(ids, labels, 63, 4, 3, [[4,8,14]])
        self.assertEqual(x["input_ids"].tolist(),[[4,63,63,63,63,8,63,63,63,63,14,63,63,63,63]])
        self.assertEqual(x["labels"].tolist(),[[-100,5,6,7,8,-100,9,-100,-100,-100,-100,15,-100,-100,-100]])
        self.assertEqual(x["position_ids"].tolist(),[[4,5,6,7,8,8,9,10,11,12,14,15,16,17,18]])

    def test_sampling_and_no_response(self):
        ids=torch.arange(16).reshape(1,16).expand(2,-1)
        labels=ids.clone();labels[0,:5]=-100;labels[1,:]=-100
        x=m.sample_dflash_anchor_blocks(ids,labels,63,4,20)
        selected=x["anchors"][0][x["valid_anchors"][0]]
        self.assertEqual(len(selected),10)
        self.assertEqual(len(selected.unique()),10)
        self.assertTrue(bool((selected>=5).all()))
        self.assertFalse(bool(x["valid_anchors"][1].any()))
        self.assertTrue(bool((x["labels"][1]==-100).all()))
        y=m.sample_dflash_anchor_blocks(torch.ones((2,1),dtype=torch.long),
            torch.full((2,1),-100),63,4,3)
        self.assertTrue(bool((y["labels"]==-100).all()))

    def test_visibility_matches_shared_ar_for_every_query(self):
        anchors=torch.tensor([[3,7,15],[5,9,14]])
        w,n,bs=4,24,8
        mask=m.dflash_anchor_attention_mask(anchors,w,n,bs,use_flex=False)[:,0]
        for b in range(2):
            for g,a in enumerate(anchors[b].tolist()):
                for q in range(w+1):
                    row=mask[b,g*(w+1)+q]
                    expected=torch.zeros(n+3*(w+1),dtype=torch.bool)
                    expected[:a]=True
                    for k in range(w+1):
                        expected[n+g*(w+1)+k]=(a+k)//bs <= (a+q)//bs
                    torch.testing.assert_close(row,expected)
        # Cache includes committed tokens in the SAME block, never the anchor.
        self.assertTrue(bool(mask[0,5,:7].all()))
        self.assertFalse(bool(mask[0,5,7:24].any()))

    def test_packed_logits_match_independent_inference(self):
        model=tiny();core=model.get_base_model()
        ids=torch.arange(1,33).reshape(1,32)
        labels=ids.clone();anchors=torch.tensor([[5,7]])
        model.train()
        with fixed_sampler(anchors):
            actual=model(input_ids=ids,labels=labels,block_size=8).logits.detach()
        layers=m.draft_layer_indices(4,2,"uniform")
        model.eval()
        expected=[]
        with torch.no_grad():
            for a in anchors[0].tolist():
                with m._peft_adapters_disabled(core):
                    cache=core.model(input_ids=ids[:,:a],use_cache=True,
                       update_past_key_values=True,generation_mode="ar",block_size=8).past_key_values
                query=torch.tensor([[ids[0,a].item(),63,63,63,63]])
                out=core.model(input_ids=query,past_key_values=cache,use_cache=False,
                    update_past_key_values=False,generation_mode="diffusion",
                    layer_indices=layers,block_size=8)
                expected.append(core.lm_head(out.last_hidden_state))
        torch.testing.assert_close(actual,torch.cat(expected,dim=1),atol=2e-6,rtol=2e-5)

    def test_future_truth_cannot_leak(self):
        model=tiny(anchors=1).train()
        ids=torch.arange(1,33).reshape(1,32)
        altered=ids.clone();altered[:,6:]=torch.flip(altered[:,6:],dims=(1,))
        with fixed_sampler([[5]]), torch.no_grad():
            first=model(input_ids=ids,labels=ids,block_size=8).logits
            second=model(input_ids=altered,labels=altered,block_size=8).logits
        torch.testing.assert_close(first,second,atol=1e-7,rtol=1e-6)

    def test_checkpoint_backward_and_loss_normalization(self):
        model=tiny().train()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
        ids=torch.arange(1,33).reshape(1,32).expand(2,-1).clone()
        anchors=torch.tensor([[5,7],[9,14]])
        labels=ids.clone()
        layout=m.sample_dflash_anchor_blocks(ids,labels,63,4,2,anchors)
        with fixed_sampler(anchors):
            out=model(input_ids=ids,labels=labels,block_size=8,num_items_in_batch=torch.tensor(64))
        expected=F.cross_entropy(out.logits[:,:-1].float().reshape(-1,64),
            layout["labels"][:,1:].reshape(-1),ignore_index=-100,reduction="sum")/64
        torch.testing.assert_close(out.loss,expected)
        out.loss.backward()
        trainable=[(n,p) for n,p in model.named_parameters() if p.requires_grad]
        self.assertTrue(all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for n,p in trainable))
        self.assertTrue(any(bool(p.grad.abs().sum()>0) for n,p in trainable))
        self.assertTrue(all(p.grad is None for p in model.parameters() if not p.requires_grad))
        skipped=[p for n,p in trainable if ".layers.1." in n or ".layers.2." in n]
        self.assertTrue(all(bool((p.grad==0).all()) for p in skipped))
        model.zero_grad()
        empty=model(input_ids=ids,labels=torch.full_like(ids,-100),block_size=8)
        self.assertEqual(empty.loss.item(),0.0)
        empty.loss.backward()

    @unittest.skipUnless(os.environ.get("OLD_MODELING_DIR"), "set OLD_MODELING_DIR to a previous modeling package to compare")
    def test_legacy_forward_identical(self):
        # Load an untouched older implementation under a different package name.
        old=Path(os.environ["OLD_MODELING_DIR"])
        pkg=types.ModuleType("legacy_test_runtime");pkg.__path__=[str(old)]
        sys.modules[pkg.__name__]=pkg
        spec=importlib.util.spec_from_file_location("legacy_test_runtime.modeling",old/"modeling.py")
        legacy=importlib.util.module_from_spec(spec);sys.modules[spec.name]=legacy;spec.loader.exec_module(legacy)
        new=tiny("random_token")
        oldbase=legacy.Fast_dLLM_QwenForCausalLM(new.config)
        oldmodel=get_peft_model(oldbase,LoraConfig(r=4,lora_alpha=8,
           target_modules=["q_proj","k_proj","v_proj","o_proj"],lora_dropout=0.0,task_type="CAUSAL_LM"))
        oldmodel.load_state_dict(new.state_dict())
        ids=torch.arange(1,33).reshape(1,32)
        torch.manual_seed(72);a=new.train()(input_ids=ids,labels=ids,block_size=8)
        torch.manual_seed(72);b=oldmodel.train()(input_ids=ids,labels=ids,block_size=8)
        torch.testing.assert_close(a.logits,b.logits,atol=0,rtol=0)
        torch.testing.assert_close(a.loss,b.loss,atol=0,rtol=0)


if __name__=="__main__":
    unittest.main(verbosity=2)
