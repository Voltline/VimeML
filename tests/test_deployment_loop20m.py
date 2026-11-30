"""Unit tests for LoopArch2 Core ML bundle export, stateless graph, and KV-batch v4 graphs."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch

from vimeml.deployment import loop_arch2_coreml as lc
from vimeml.training.joint_zh13 import SPECIAL
from vimeml.training.model_loop_arch2 import FORMAT as CKPT_FORMAT, LoopArch2Config, LoopArch2Decoder

TOK = Path(__file__).resolve().parents[1] / "artifacts/tokenizers/zh-v13/zh-unigram-12288/tokenizer.model"


def _tiny_configs():
    return {
        "none_gqa": LoopArch2Config(
            vocab_size=256, context_length=32, d_model=64, n_heads=4, n_kv_heads=2, d_ff=128,
            n_prelude=2, n_core=0, n_coda=0, n_loops=1, loop_schedule="none",
            step_norm=False, input_injection=False, lora_rank=0, share_loop_kv=False,
        ),
        "cycle_strict": LoopArch2Config(
            vocab_size=256, context_length=32, d_model=64, n_heads=4, n_kv_heads=2, d_ff=128,
            n_prelude=1, n_core=2, n_coda=1, n_loops=2, loop_schedule="cycle",
            step_norm=True, input_injection=True, lora_rank=0, share_loop_kv=False,
        ),
        "adj_lora": LoopArch2Config(
            vocab_size=256, context_length=32, d_model=64, n_heads=4, n_kv_heads=2, d_ff=128,
            n_prelude=1, n_core=2, n_coda=1, n_loops=2, loop_schedule="adjacent",
            step_norm=True, input_injection=True, lora_rank=8, share_loop_kv=False,
        ),
        "cycle_kvshare": LoopArch2Config(
            vocab_size=256, context_length=32, d_model=64, n_heads=4, n_kv_heads=1, d_ff=128,
            n_prelude=1, n_core=2, n_coda=1, n_loops=2, loop_schedule="cycle",
            step_norm=True, input_injection=True, lora_rank=8, share_loop_kv=True,
        ),
    }


def _random_loop_model(cfg: LoopArch2Config, seed: int = 42) -> LoopArch2Decoder:
    torch.manual_seed(seed)
    model = LoopArch2Decoder(cfg).eval()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "loras" in name or "inject_gates" in name:
                param.normal_(0.0, 0.05)
    return model


class TestLoopArch2Deployment(unittest.TestCase):
    def test_stateless_and_kv_batch_v4_parity_all_modes(self):
        for name, cfg in _tiny_configs().items():
            with self.subTest(arm=name):
                model = _random_loop_model(cfg)
                ref = lc.TorchReference(model)

                # Stateless trace + parity across lengths
                traced_st = lc.trace_stateless(model)
                ids = torch.randint(8, cfg.vocab_size, (1, 13), dtype=torch.int32)
                torch.testing.assert_close(traced_st(ids), model(ids.long()), atol=5e-5, rtol=5e-5)

                # KV-batch v4 eager & traced parity across all 4 functions
                traced_fns = {f: lc.trace_kv(model, f) for f in lc.FUNCTIONS}
                eager_runner = lc.TorchRunnerLoop(model, kv="fp32")
                traced_runner = lc.TorchRunnerLoop(model, kv="fp32", graphs=traced_fns)
                for label, runner in (("eager", eager_runner), ("traced", traced_runner)):
                    checks = [
                        lc.check_step(ref, runner, "logits", batch=4, tokens=1, prefix=7, strict=True, tolerance=5e-5),
                        lc.check_step(ref, runner, "scored", batch=4, tokens=2, prefix=5, strict=True, tolerance=5e-5),
                        lc.check_score(ref, runner, count=19, prefix=6, prefill="prefix", sum_tolerance=2e-4),
                        lc.check_prefix(ref, runner, tolerance=5e-5),
                    ]
                    for c in checks:
                        self.assertEqual(c["rows_outside_tolerance"], 0, msg=f"{name}/{label}: {c}")

    def test_bundle_export_and_reload(self):
        if not TOK.is_file():
            self.skipTest("Tokenizer file absent")
        from vimeml.training.data import file_sha
        cfg = LoopArch2Config(
            vocab_size=12288, context_length=128, d_model=64, n_heads=4, n_kv_heads=2, d_ff=128,
            n_prelude=1, n_core=2, n_coda=1, n_loops=2, loop_schedule="cycle",
            step_norm=True, input_injection=True, lora_rank=8, share_loop_kv=True,
        )
        model = _random_loop_model(cfg, seed=7)
        tok_sha = file_sha(TOK)
        ckpt_payload = {
            "format": CKPT_FORMAT,
            "architecture": lc.ARCHITECTURE,
            "model_config": model.configuration(),
            "model": model.state_dict(),
            "step": 45000,
            "config": {"arm": "test_kvshare"},
            "tokenizer_identity": {"tokenizer_model_sha256": tok_sha, "special_ids": SPECIAL, "reserved_ids": {}},
        }
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            ckpt = td / "final.pt"
            torch.save(ckpt_payload, ckpt)
            bundle = td / "bundle"
            manifest = lc.export_bundle(ckpt, TOK.parent, bundle, "vimeml-zh-loop20m-test", "test_kvshare")
            self.assertEqual(manifest["kv_cache_layers"], model.kv_cache_layers)
            self.assertEqual(manifest["cache_shape"], [model.kv_cache_layers, 1, 2, 128, 16])
            lm = lc.BundleLMLoop(bundle)
            x = torch.tensor([[2, 10, 25, 40]], dtype=torch.long)
            with torch.inference_mode():
                torch.testing.assert_close(lm.model(x), model(x), atol=0.0, rtol=0.0)
            ref_info = lc.prepare_reference(bundle, td / "ref")
            self.assertLessEqual(ref_info["kv_steps"]["max_abs_vs_stateless"], lc.TOLERANCE)


if __name__ == "__main__":
    unittest.main()
