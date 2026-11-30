"""Synthetic unit tests for LoopArch2Decoder, training integration, and search backends."""
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/zh/training"))

from vimeml.benchmarks.predict_zh import VimeLM  # noqa: E402
from vimeml.benchmarks.zh13_lm_scores import load as load_zh_ckpt  # noqa: E402
from vimeml.deployment.zh_torch_backend import ModelBatchBackend  # noqa: E402
from vimeml.deployment.zh_torch_graph import GraphBackend  # noqa: E402
from vimeml.training import joint_zh13, joint_zh_pinyin  # noqa: E402
from vimeml.training.model_loop_arch2 import (  # noqa: E402
    ARCHITECTURE,
    FORMAT,
    LoopArch2Config,
    LoopArch2Decoder,
    LoRAAdapter,
    parameter_count_for,
)
from vimeml.training.train import optimizer_for  # noqa: E402

EXPECTED_ARM_PARAMS = {
    "a0_arch2_l10": 20_087_936,
    "a1_deep_l18": 19_982_144,
    "a2_cycle_strict": 20_098_176,
    "a3_cycle_lora": 20_192_384,
    "a4_adj_lora": 20_192_384,
    "a5_cycle_3x_lora": 20_226_176,
    "a6_isoflops_l6to10": 14_146_176,
    "a7_cycle_kvshare": 20_060_800,
}

TINY_CASES = {
    "none": LoopArch2Config(
        vocab_size=96, context_length=32, d_model=64, n_heads=4, n_kv_heads=2, d_ff=128,
        n_prelude=3, n_core=0, n_coda=0, n_loops=1, loop_schedule="none",
        step_norm=False, input_injection=False, lora_rank=0, share_loop_kv=False,
    ),
    "cycle_strict": LoopArch2Config(
        vocab_size=96, context_length=32, d_model=64, n_heads=4, n_kv_heads=2, d_ff=128,
        n_prelude=1, n_core=2, n_coda=1, n_loops=2, loop_schedule="cycle",
        step_norm=True, input_injection=True, lora_rank=0, share_loop_kv=False,
    ),
    "cycle_lora": LoopArch2Config(
        vocab_size=96, context_length=32, d_model=64, n_heads=4, n_kv_heads=2, d_ff=128,
        n_prelude=1, n_core=2, n_coda=1, n_loops=2, loop_schedule="cycle",
        step_norm=True, input_injection=True, lora_rank=8, share_loop_kv=False,
    ),
    "adj_lora": LoopArch2Config(
        vocab_size=96, context_length=32, d_model=64, n_heads=4, n_kv_heads=2, d_ff=128,
        n_prelude=1, n_core=2, n_coda=1, n_loops=2, loop_schedule="adjacent",
        step_norm=True, input_injection=True, lora_rank=8, share_loop_kv=False,
    ),
    "cycle_3x_lora": LoopArch2Config(
        vocab_size=96, context_length=32, d_model=64, n_heads=4, n_kv_heads=2, d_ff=128,
        n_prelude=1, n_core=2, n_coda=1, n_loops=3, loop_schedule="cycle",
        step_norm=True, input_injection=True, lora_rank=8, share_loop_kv=False,
    ),
    "cycle_kvshare": LoopArch2Config(
        vocab_size=96, context_length=32, d_model=64, n_heads=4, n_kv_heads=2, d_ff=128,
        n_prelude=1, n_core=2, n_coda=1, n_loops=2, loop_schedule="cycle",
        step_norm=True, input_injection=True, lora_rank=8, share_loop_kv=True,
    ),
}


def _randomize_recurrent_deltas(model: LoopArch2Decoder, seed: int = 1234):
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        if model.inject_gates is not None:
            model.inject_gates.normal_(mean=0.0, std=0.25, generator=gen)
        for module in model.modules():
            if isinstance(module, LoRAAdapter):
                module.up.weight.normal_(mean=0.0, std=0.05, generator=gen)


class _DummyProcessor:
    def __init__(self, vocab_size: int):
        self._v = vocab_size

    def get_piece_size(self):
        return self._v

    def is_control(self, i):
        return i < 8

    def is_unknown(self, i):
        return i == 1

    def is_byte(self, i):
        return False

    def id_to_piece(self, i):
        return "的" if i >= 8 else ""


class LoopArch2Test(unittest.TestCase):
    def test_production_arm_parameter_counts(self):
        import prepare_loop20m_configs as cfg_gen
        self.assertEqual(set(cfg_gen.ARMS), set(EXPECTED_ARM_PARAMS))
        for name, cfg in cfg_gen.ARMS.items():
            self.assertEqual(parameter_count_for(cfg), EXPECTED_ARM_PARAMS[name], msg=name)

    def test_gradients_causality_and_inference_parity(self):
        torch.manual_seed(42)
        for name, cfg in TINY_CASES.items():
            with self.subTest(mode=name):
                model = LoopArch2Decoder(cfg)
                _randomize_recurrent_deltas(model)

                # Zero-duplicate and zero-unused parameter check
                params = list(model.parameters())
                self.assertEqual(len({id(p) for p in params}), len(params))
                optimizer = optimizer_for(
                    model, {"weight_decay": 0.1, "learning_rate": 1e-3, "beta1": 0.9, "beta2": 0.95},
                    torch.device("cpu"),
                )
                optimizer.zero_grad(set_to_none=True)
                ids = torch.randint(4, cfg.vocab_size, (3, 18))
                labels = ids.clone()
                labels[:, :3] = -100
                out = model(ids, labels)
                out["loss_sum"].backward()
                for pname, p in model.named_parameters():
                    self.assertIsNotNone(p.grad, msg=f"{name}: missing grad on {pname}")
                    self.assertTrue(torch.isfinite(p.grad).all().item(), msg=f"{name}: non-finite grad on {pname}")

                model.eval()
                with torch.inference_mode():
                    # Causal invariance
                    ids_alt = ids.clone()
                    ids_alt[:, 9:] = torch.randint(4, cfg.vocab_size, (3, 9))
                    full_a = model(ids)
                    full_b = model(ids_alt)
                    self.assertLess(float((full_a[:, :9] - full_b[:, :9]).abs().max()), 1e-5)

                    # forward == forward_cached (prefill + chunk + single-token steps)
                    cache = model.new_cache(batch_size=3)
                    self.assertEqual(cache.key.shape[0], cfg.kv_cache_layers)
                    p1 = model.forward_cached(ids[:, :6], cache)
                    p2 = model.forward_cached(ids[:, 6:11], cache)
                    steps = [model.forward_cached(ids[:, t:t + 1], cache) for t in range(11, 18)]
                    cached = torch.cat([p1, p2, *steps], dim=1)
                    self.assertLess(float((full_a - cached).abs().max()), 1e-5)

                    # ModelBatchBackend prefill + unequal-length batched decode
                    backend = ModelBatchBackend(model, "cpu")
                    row0 = ids[0, :7].tolist()
                    row1 = ids[1, :11].tolist()
                    l0, s0 = backend.prefill(row0[:-1])
                    l1, s1 = backend.prefill(row1[:-1])
                    d_logits, next_states = backend.decode([row0[-1], row1[-1]], [s0, s1])
                    ref0 = full_a[0, len(row0) - 2]
                    ref1 = full_a[1, len(row1) - 2]
                    self.assertLess(float((l0 - ref0).abs().max()), 1e-5)
                    self.assertLess(float((l1 - ref1).abs().max()), 1e-5)
                    self.assertLess(float((d_logits[0] - full_a[0, len(row0) - 1]).abs().max()), 1e-5)
                    self.assertLess(float((d_logits[1] - full_a[1, len(row1) - 1]).abs().max()), 1e-5)
                    # Second decode step
                    t0, t1 = int(ids[0, 7]), int(ids[1, 11])
                    d2_logits, _ = backend.decode([t0, t1], next_states)
                    self.assertLess(float((d2_logits[0] - full_a[0, 7]).abs().max()), 1e-5)
                    self.assertLess(float((d2_logits[1] - full_a[1, 11]).abs().max()), 1e-5)

                    # VimeLM prefill + multi-beam extend vs forward
                    vime = VimeLM(model, _DummyProcessor(cfg.vocab_size), "cpu", {"bos": 2, "eos": 3})
                    ctxs = [ids[0, :5].tolist(), ids[1, :8].tolist()]
                    v_cache, v_first = vime.prefill(ctxs)
                    self.assertEqual(v_cache["keys"].shape[0], cfg.kv_cache_layers)
                    self.assertLess(float((v_first[0] - full_a[0, 4].log_softmax(-1)).abs().max()), 1e-5)
                    self.assertLess(float((v_first[1] - full_a[1, 7].log_softmax(-1)).abs().max()), 1e-5)
                    suffix0 = torch.tensor([[int(ids[0, 5]), int(ids[0, 6])], [11, 12]])
                    suffix1 = torch.tensor([[int(ids[1, 8]), int(ids[1, 9])], [13, 14]])
                    ext = vime.extend(v_cache, [0, 1], torch.stack([suffix0, suffix1]))
                    ref_s0 = model(torch.cat([ids[0, :5], suffix0[0]])[None])[0, -1].log_softmax(-1)
                    ref_s1 = model(torch.cat([ids[1, :8], suffix1[1]])[None])[0, -1].log_softmax(-1)
                    self.assertLess(float((ext[0, 0] - ref_s0).abs().max()), 1e-5)
                    self.assertLess(float((ext[1, 1] - ref_s1).abs().max()), 1e-5)

    def test_checkpoint_roundtrip_and_plan_building(self):
        import prepare_loop20m_configs as cfg_gen
        tok_path = ROOT / "artifacts/tokenizers/zh-v13/zh-unigram-12288/tokenizer.model"
        if not tok_path.is_file():
            self.skipTest("Tokenizer unavailable")
        cfg = TINY_CASES["cycle_kvshare"]
        tiny_cfg = LoopArch2Config(
            vocab_size=12288, context_length=32, d_model=64, n_heads=4, n_kv_heads=2, d_ff=128,
            n_prelude=1, n_core=2, n_coda=1, n_loops=2, loop_schedule="cycle",
            step_norm=True, input_injection=True, lora_rank=8, share_loop_kv=True,
        )
        model = LoopArch2Decoder(tiny_cfg)
        _randomize_recurrent_deltas(model)
        from vimeml.training.data import file_sha
        tok_sha = file_sha(tok_path)
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "loop_test.pt"
            torch.save({
                "format": FORMAT,
                "architecture": ARCHITECTURE,
                "model": model.state_dict(),
                "model_config": model.configuration(),
                "step": 123,
                "config": {"arm": "test_arm"},
                "posttraining": {"stage": "zh-pinyin-s1"},
                "tokenizer_identity": {"tokenizer_model_sha256": tok_sha, "vocab_size": 12288,
                                       "special_ids": joint_zh13.SPECIAL},
            }, ckpt)
            loaded, _, meta = load_zh_ckpt(ckpt, tok_path, "cpu")
            self.assertEqual(meta["posttraining"], "zh-pinyin-s1")
            x = torch.randint(4, 12288, (2, 12))
            with torch.inference_mode():
                self.assertLess(float((model(x) - loaded(x)).abs().max()), 1e-6)

        # Config plan building without reading huge token stores
        for name, prod_cfg in cfg_gen.ARMS.items():
            base_cfg = tomllib.loads(cfg_gen.render_base_toml(name, prod_cfg))
            base_plan = joint_zh13.build_plan(base_cfg, ROOT, verify_files=False)
            self.assertEqual(base_plan["parameters"], EXPECTED_ARM_PARAMS[name])
            self.assertEqual(base_plan["architecture"], ARCHITECTURE)

            with tempfile.NamedTemporaryFile(suffix=".pt") as dummy:
                kd_cfg = tomllib.loads(cfg_gen.render_kd_toml(name, prod_cfg, dummy.name, "0" * 64))
                kd_plan = joint_zh_pinyin.build_plan(kd_cfg, ROOT, verify_files=False)
                self.assertEqual(kd_plan["parameters"], EXPECTED_ARM_PARAMS[name])
                self.assertEqual(kd_plan["architecture"], ARCHITECTURE)

    def test_dynamo_fullgraph_trace(self):
        torch.manual_seed(7)
        for name in ("none", "adj_lora", "cycle_kvshare"):
            cfg = TINY_CASES[name]
            with self.subTest(dynamo_mode=name):
                model = LoopArch2Decoder(cfg).eval()
                _randomize_recurrent_deltas(model)
                ids = torch.randint(4, cfg.vocab_size, (2, 8))
                with torch.inference_mode():
                    ref = model(ids)
                compiled = torch.compile(model.hidden_states, fullgraph=True, dynamic=True, backend="eager")
                with torch.inference_mode():
                    out = model.lm_head(compiled(ids, model.positions_for(ids)))
                self.assertLess(float((out - ref).abs().max()), 1e-5)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for GraphBackend and torch.compile checks")
    def test_cuda_graph_and_compile_backbone(self):
        for name in ("none", "adj_lora", "cycle_kvshare"):
            cfg = TINY_CASES[name]
            with self.subTest(cuda_mode=name):
                model = LoopArch2Decoder(cfg)
                _randomize_recurrent_deltas(model)
                model.eval()
                ids = torch.randint(4, cfg.vocab_size, (2, 14), device="cuda")
                with torch.inference_mode():
                    ref = LoopArch2Decoder(cfg)
                    ref.load_state_dict(model.state_dict(), strict=True)
                    ref = ref.to("cuda").float().eval()
                    expected = ref(ids)

                    # GraphBackend FP32 & FP16
                    for dtype, tol in ((torch.float32, 1e-4), (torch.float16, 2e-2)):
                        gb = GraphBackend(model, device="cuda", rows=4, widths=(8, 16, 32), dtype=dtype)
                        self.assertEqual(gb.layers, cfg.kv_cache_layers)
                        p_logits, state = gb.prefill(ids[0, :6].tolist())
                        self.assertLess(float((p_logits - expected[0, 5]).abs().max()), tol)
                        d_logits, _ = gb.decode([int(ids[0, 6]), int(ids[0, 7])], [state, state])
                        self.assertLess(float((d_logits[0] - expected[0, 6]).abs().max()), tol)

                # torch.compile fullgraph + bf16 autocast parity
                compiled_model = LoopArch2Decoder(cfg)
                compiled_model.load_state_dict(model.state_dict(), strict=True)
                compiled_model = compiled_model.to("cuda").train()
                info = compiled_model.compile_backbone()
                self.assertTrue(info["dynamic_shapes"])
                labels = ids.clone()
                labels[:, :2] = -100
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = compiled_model(ids, labels)
                out["loss_sum"].backward()
                for p in compiled_model.parameters():
                    self.assertIsNotNone(p.grad)
                    self.assertTrue(torch.isfinite(p.grad).all().item())


if __name__ == "__main__":
    unittest.main()
