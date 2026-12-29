"""Lightweight toy-shape unit tests for the modular zh-v3 decoder family."""
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/zh/training"))

import prepare_v3_w1_configs as cfg_gen  # noqa: E402
import prepare_v3_w2_configs as cfg_w2  # noqa: E402
import prepare_v3_w3_configs as cfg_w3  # noqa: E402
import prepare_v3_w5_configs as cfg_w5  # noqa: E402
import prepare_v3_w6_configs as cfg_w6  # noqa: E402
import train_v3_inc_kl  # noqa: E402
from vimeml.benchmarks.predict_zh import VimeLM  # noqa: E402
from vimeml.deployment import zh_inc_search, zh_v3_coreml  # noqa: E402
from vimeml.deployment.zh_inc_search import SnapshotStackDecoder  # noqa: E402
from vimeml.deployment.zh_torch_backend import ModelBatchBackend  # noqa: E402
from vimeml.training import joint_zh_pinyin  # noqa: E402
from vimeml.training.model_zh_v3 import (  # noqa: E402
    ZhV3Config,
    ZhV3Decoder,
    clone_fake_int8_b32,
    deployed_parameter_count_for,
    parameter_count_for,
)


class _DummyProcessor:
    def __init__(self, vocab_size: int = 96):
        self._vocab = vocab_size

    def get_piece_size(self):
        return self._vocab

    def is_control(self, i):
        return i < 8

    def is_unknown(self, i):
        return i == 1

    def is_byte(self, i):
        return False

    def id_to_piece(self, i):
        return f"c{i}"


def _toy_configs() -> dict[str, ZhV3Config]:
    base = dict(vocab_size=96, context_length=32, d_model=64, d_emb=64, n_layers=4, n_heads=2, n_kv_heads=1, d_ff=128)
    return {
        "anchor": ZhV3Config(**base),
        "emb32": ZhV3Config(**{**base, "d_emb": 32}),
        "openelm": ZhV3Config(**{**base, "layer_d_ffs": (64, 96, 128, 160)}),
        "kvshare": ZhV3Config(**{**base, "kv_sources": (-1, -1, 0, 1)}),
        "conv_hyb": ZhV3Config(**{**base, "layer_kinds": ("conv", "conv", "attn", "attn"), "conv_kernel": 3}),
        "qkv_conv": ZhV3Config(**{**base, "qkv_conv_kernel": 3}),
        "dual_exit": ZhV3Config(**{**base, "fast_exit_layer": 2, "fast_exit_weight": 0.3, "fast_self_kl_weight": 0.1}),
        "softcap": ZhV3Config(**{**base, "logit_softcap": 30.0}),
        "hyb_qkv_mtp": ZhV3Config(**{
            **base, "layer_kinds": ("conv", "conv", "attn", "attn"), "conv_kernel": 3,
            "qkv_conv_kernel": 3, "mtp_weight": 0.25, "mtp_d_ff": 64,
        }),
        "minimal_op": ZhV3Config(
            vocab_size=96, context_length=32, d_model=64, d_emb=64, n_layers=3,
            n_heads=2, n_kv_heads=1, d_ff=128,
            fused_qkv=True, fused_ffn=True, pos_encoding="learned", qk_norm=False,
        ),
    }


class TestModelZhV3(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_wave1_meta_parameter_counts_and_config_roundtrip(self):
        for name, cfg in cfg_gen.ARMS.items():
            count = parameter_count_for(cfg)
            self.assertGreater(count, 18_000_000, name)
            self.assertLess(count, 22_000_000, name)
            self.assertEqual(cfg.d_model % 64, 0, name)
            self.assertEqual(cfg.d_emb % 64, 0, name)
            for w in cfg.resolved_d_ffs:
                self.assertEqual(w % 64, 0, name)
            # Round-trip list <-> tuple as JSON/TOML would
            raw_dict = {k: list(v) if isinstance(v, tuple) else v for k, v in cfg.__dict__.items()}
            self.assertEqual(ZhV3Config(**raw_dict), cfg)
        # Ensure base TOML generator produces valid syntax for all 8 arms
        for name, cfg in cfg_gen.ARMS.items():
            text = cfg_gen.render_base_toml(name, cfg)
            self.assertIn('architecture = "tiny_gpt_zh_v3"', text)
            self.assertIn(f"v3-{name}-base", text)

    def test_causality_and_incremental_backend_parity(self):
        for name, cfg in _toy_configs().items():
            model = ZhV3Decoder(cfg).eval()
            backend = ModelBatchBackend(model, "cpu")
            # Causality check: changing future token leaves earlier logits unchanged
            x1 = torch.randint(8, cfg.vocab_size, (2, 12))
            x2 = x1.clone()
            x2[:, 9:] = (x2[:, 9:] + 1) % (cfg.vocab_size - 8) + 8
            with torch.inference_mode():
                y1 = model(x1)
                y2 = model(x2)
            self.assertLess(float((y1[:, :9] - y2[:, :9]).abs().max()), 1e-5, name)

            # Variable-length ModelBatchBackend prefill + batched decode parity
            seqs = [[2, 11, 12, 13, 14, 15], [2, 20, 21, 22]]
            expected = []
            with torch.inference_mode():
                for s in seqs:
                    expected.append(model(torch.tensor([s]))[0].float())
            for fast_flag in ((False, True) if model.has_fast_exit else (False,)):
                model.search_use_fast_exit = fast_flag
                exp = []
                with torch.inference_mode():
                    for s in seqs:
                        exp.append(model(torch.tensor([s]))[0].float())
                l0, st0 = backend.prefill(seqs[0][:2])
                l1, st1 = backend.prefill(seqs[1][:1])
                self.assertLess(float((l0 - exp[0][1]).abs().max()), 1e-5, (name, fast_flag))
                self.assertLess(float((l1 - exp[1][0]).abs().max()), 1e-5, (name, fast_flag))
                # Step both rows with mismatched lengths (2 vs 1)
                out, states = backend.decode([seqs[0][2], seqs[1][1]], [st0, st1])
                self.assertLess(float((out[0] - exp[0][2]).abs().max()), 1e-5, (name, fast_flag))
                self.assertLess(float((out[1] - exp[1][1]).abs().max()), 1e-5, (name, fast_flag))
                # Step one more time with lengths (3 vs 2)
                out2, _ = backend.decode([seqs[0][3], seqs[1][2]], states)
                self.assertLess(float((out2[0] - exp[0][3]).abs().max()), 1e-5, (name, fast_flag))
                self.assertLess(float((out2[1] - exp[1][2]).abs().max()), 1e-5, (name, fast_flag))
            model.search_use_fast_exit = False

    def test_predict_prefill_extend_parity(self):
        proc = _DummyProcessor(96)
        special = {"pad": 0, "unk": 1, "bos": 2, "eos": 3}
        for name, cfg in _toy_configs().items():
            model = ZhV3Decoder(cfg).eval()
            lm = VimeLM(model, proc, "cpu", special)
            contexts = [[2, 10, 11, 12, 13], [2, 20, 21], [2, 30]]
            cache, first = lm.prefill(contexts)
            for i, ctx in enumerate(contexts):
                want = lm.logprobs([ctx])[0]
                self.assertLess(float((first[i] - want).abs().max()), 1e-5, (name, "prefill", i))
            # Extend alive rows [0, 2] with B=3 beams and suffix len s=3 (crosses conv_kernel=3)
            tokens = torch.randint(8, cfg.vocab_size, (2, 3, 3), dtype=torch.long)
            ext = lm.extend(cache, [0, 2], tokens)
            for a, row_idx in enumerate([0, 2]):
                for b in range(3):
                    full_seq = contexts[row_idx] + tokens[a, b].tolist()
                    want = lm.logprobs([full_seq])[0]
                    self.assertLess(float((ext[a, b] - want).abs().max()), 1e-5, (name, "extend", a, b))

    def test_dual_exit_training_and_eval_loss(self):
        cfg = _toy_configs()["dual_exit"]
        model = ZhV3Decoder(cfg)
        ids = torch.randint(8, cfg.vocab_size, (3, 10))
        labels = ids.clone()
        labels[:, :3] = -100
        model.train()
        out_train = model(ids, labels)
        out_train["loss_sum"].backward()
        self.assertTrue(torch.isfinite(out_train["loss_sum"]).item())
        self.assertIsNotNone(model.fast_norm.weight.grad)
        self.assertIsNotNone(model.blocks[-1].ffn.down.weight.grad)
        # Eval mode returns pure full-depth loss
        model.eval()
        with torch.inference_mode():
            out_eval = model(ids, labels)["loss_sum"]
            full_logits = model(ids)
            valid = labels != -100
            want = torch.nn.functional.cross_entropy(full_logits[valid].float(), labels[valid], reduction="sum")
        self.assertLess(float((out_eval - want).abs()), 1e-4)

    def test_fake_int8_b32_preserves_tying_and_joint_pinyin_dispatch(self):
        cfg = _toy_configs()["emb32"]
        model = ZhV3Decoder(cfg).eval()
        q = clone_fake_int8_b32(model, block_size=32)
        self.assertIs(q.lm_head.weight, q.token_embedding.weight)
        self.assertGreater(float((q.token_embedding.weight - model.token_embedding.weight).abs().max()), 0.0)
        self.assertEqual(joint_zh_pinyin.FAMILIES["tiny_gpt_zh_v3"][1], ZhV3Decoder)

    def test_wave2_meta_parameter_counts_and_kv_budget(self):
        for name, cfg in cfg_w2.ARMS.items():
            deployed = deployed_parameter_count_for(cfg)
            self.assertGreaterEqual(deployed, 19_500_000, name)
            self.assertLessEqual(deployed, 20_300_000, name)
            self.assertIn(cfg.kv_cache_layers, (8, 10), name)
            self.assertEqual(cfg.d_model % 64, 0, name)
            self.assertEqual(cfg.d_emb % 64, 0, name)
            for w in cfg.resolved_d_ffs:
                self.assertEqual(w % 64, 0, name)
            raw_dict = {k: list(v) if isinstance(v, tuple) else v for k, v in cfg.__dict__.items()}
            self.assertEqual(ZhV3Config(**raw_dict), cfg)
            text = cfg_w2.render_base_toml(name, cfg)
            self.assertIn('architecture = "tiny_gpt_zh_v3"', text)
            self.assertIn(f"v3-{name}-base", text)

    def test_mtp_mask_losses_and_zero_cost_export(self):
        cfg = _toy_configs()["hyb_qkv_mtp"]
        model = ZhV3Decoder(cfg)
        ids = torch.randint(8, cfg.vocab_size, (3, 12))
        ids[0, 5] = 0  # <pad>
        ids[1, 6] = 2  # <bos>
        labels = ids.clone()
        labels[:, :3] = -100
        labels[0, 5] = 10
        labels[1, 6] = 11

        mask = model.mtp_valid_mask(ids, labels)
        self.assertFalse(bool(mask[0, 4].item()))
        self.assertFalse(bool(mask[1, 5].item()))
        self.assertTrue(bool(mask[2, 4].item()))

        # Stage-1 forward + backward with MTP
        model.train()
        out = model(ids, labels)
        out["loss_sum"].backward()
        self.assertTrue(torch.isfinite(out["loss_sum"]).item())
        self.assertIsNotNone(model.mtp.fuse.weight.grad)
        self.assertIsNotNone(model.blocks[0].dw_conv.weight.grad)
        model.zero_grad(set_to_none=True)

        # Stage-2 KD with MTP (mixed soft + hard rows)
        teacher_logits = torch.randn(3, 12, cfg.vocab_size)
        hard = torch.tensor([False, True, False])
        logits, mtp_extra = model.forward_kd_with_mtp(ids, labels, teacher_logits, 0.5, 1.0, hard=hard)
        main_loss, _, _ = joint_zh_pinyin.distilled_loss(logits[~hard], teacher_logits[~hard], labels[~hard], 0.5, 1.0)
        (main_loss + mtp_extra).backward()
        self.assertTrue(torch.isfinite(mtp_extra).item())
        self.assertIsNotNone(model.mtp.ffn.down.weight.grad)

        # Zero-cost export strips mtp.* and produces identical eval logits
        model.eval()
        state, cfg_dict = model.export_deployed_state_dict()
        self.assertFalse(any(k.startswith("mtp.") for k in state))
        self.assertEqual(cfg_dict["mtp_weight"], 0.0)
        deployed = ZhV3Decoder(ZhV3Config(**cfg_dict)).eval()
        deployed.load_state_dict(state, strict=True)
        self.assertEqual(deployed.parameter_count(), model.deployed_parameter_count())
        with torch.inference_mode():
            self.assertEqual(float((model(ids) - deployed(ids)).abs().max()), 0.0)

        # clone_fake_int8_b32 skips mtp.* and respects quantize_conv=False
        q_conv = clone_fake_int8_b32(model, block_size=32, quantize_conv=True)
        q_fp16 = clone_fake_int8_b32(model, block_size=32, quantize_conv=False)
        self.assertEqual(float((q_conv.mtp.fuse.weight - model.mtp.fuse.weight).abs().max()), 0.0)
        self.assertGreater(float((q_conv.blocks[0].dw_conv.weight - model.blocks[0].dw_conv.weight).abs().max()), 0.0)
        self.assertEqual(float((q_fp16.blocks[0].dw_conv.weight - model.blocks[0].dw_conv.weight).abs().max()), 0.0)

    def test_compile_backbone_dynamic_sequence_buckets(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA required for compile_backbone dynamic bucket check")
        for cfg_key in ("hyb_qkv_mtp", "minimal_op"):
            cfg = _toy_configs()[cfg_key]
            model = ZhV3Decoder(cfg).to("cuda").train()
            info = model.compile_backbone()
            self.assertTrue(info["dynamic_shapes"], cfg_key)
            for seq_len in range(4, 28, 2):  # 12 distinct lengths (> Dynamo recompile_limit=8)
                ids = torch.randint(8, cfg.vocab_size, (2, seq_len), device="cuda")
                labels = ids.clone()
                labels[:, :1] = -100
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    out = model(ids, labels)
                self.assertTrue(torch.isfinite(out["loss_sum"]).item(), f"{cfg_key} seq_len={seq_len}")
                out["loss_sum"].backward()
                model.zero_grad(set_to_none=True)

    def test_wave3_configs_simpo_loss_and_snapshot_rollback(self):
        self.assertEqual(len(cfg_w3.ARMS), 8)
        for name, cfg in cfg_w3.ARMS.items():
            deployed = deployed_parameter_count_for(cfg)
            self.assertGreaterEqual(deployed, 19_900_000, name)
            self.assertLessEqual(deployed, 20_100_000, name)
            self.assertIn(cfg.kv_cache_layers, (8, 10), name)
            self.assertEqual(cfg.d_model % 64, 0, name)
            self.assertEqual(cfg.d_emb % 64, 0, name)
            for w in cfg.resolved_d_ffs:
                self.assertEqual(w % 64, 0, name)
            base_toml = cfg_w3.render_base_toml(name)
            self.assertNotIn("budget_fraction", base_toml, name)
            self.assertIn('architecture = "tiny_gpt_zh_v3"', base_toml)
            if name.endswith("_s1"):
                self.assertIn("zh13-12k-fresh-s1-c128", base_toml)
                self.assertIn("03bd8d21cf30b21c160362aa13bddbb47b59ee6657a024df38aa03adc94fec1d", base_toml)
            else:
                self.assertIn("zh13-12k-fresh-s2-c128", base_toml)
                self.assertIn("8ccce008147ddf6d1c70ea3cedc1f63c12c011063678ffcc1f534a20442e0a7a", base_toml)

        # Toy SimPO loss finite + gradient flow
        pos_logits = torch.randn(4, 6, 32, requires_grad=True)
        neg_logits = torch.randn(4, 6, 32, requires_grad=True)
        pos_labels = torch.tensor([[-100, 3, 4, 5, 6, -100], [-100, 7, 8, -100, -100, -100],
                                   [-100, -100, 9, 10, 11, 3], [-100, 12, 13, 14, -100, -100]])
        neg_labels = pos_labels.clone()
        neg_labels[:, 2] = 15
        loss = train_v3_inc_kl.simpo_preference_loss(pos_logits, pos_labels, neg_logits, neg_labels)
        self.assertTrue(torch.isfinite(loss).item())
        self.assertGreater(float(loss.item()), 0.0)
        loss.backward()
        self.assertIsNotNone(pos_logits.grad)
        self.assertIsNotNone(neg_logits.grad)

        # SnapshotStackDecoder rollback state restoration
        class _DummyInner:
            def __init__(self):
                self.committed_text = ""
                self.committed_key_pos = 0
                self.ctx_kv_ready = False
                self.prev_top1 = ""
                self.prev_tail_paths = []

            def step(self, keys: str):
                if len(keys) >= 6 and self.committed_key_pos == 0:
                    self.committed_text = "ab"
                    self.committed_key_pos = 3
                self.ctx_kv_ready = True
                self.prev_top1 = f"p:{keys}"
                self.prev_tail_paths = [(len(keys),)]
                return self.prev_top1, {"committed_chars": len(self.committed_text)}

        snap = SnapshotStackDecoder(_DummyInner())
        for k in ("a", "ab", "abc", "abcd", "abcde", "abcdef"):
            snap.step_to(k)
        self.assertEqual(snap.inner.committed_text, "ab")
        self.assertEqual(snap.inner.committed_key_pos, 3)
        snap.step_to("abc")
        self.assertEqual(snap.inner.committed_text, "")
        self.assertEqual(snap.inner.committed_key_pos, 0)
        self.assertEqual(snap.inner.prev_top1, "p:abc")
        for k in ("abcd", "abcde", "abcdef"):
            p, _ = snap.step_to(k)
        self.assertEqual(p, "p:abcdef")
        self.assertEqual(snap.inner.committed_text, "ab")
        self.assertEqual(snap.inner.committed_key_pos, 3)

    def test_wave5_configs_coreml_b_gt_1_parity_and_rescore_gating(self):
        self.assertEqual(len(cfg_w5.ARMS), 8)
        for name, cfg in cfg_w5.ARMS.items():
            deployed = deployed_parameter_count_for(cfg)
            self.assertGreater(deployed, 8_000_000, name)
            self.assertLess(deployed, 15_000_000, name)
            self.assertEqual(cfg.d_model % 64, 0, name)
            self.assertEqual(cfg.d_emb % 64, 0, name)
            self.assertEqual(cfg.d_ff % 64, 0, name)
            self.assertTrue(cfg.fused_qkv and cfg.fused_ffn, name)
            self.assertEqual(cfg.conv_kernel, 5, name)
            self.assertEqual(cfg.qkv_conv_kernel, 0, name)
            raw_dict = {k: list(v) if isinstance(v, tuple) else v for k, v in cfg.__dict__.items()}
            self.assertEqual(ZhV3Config(**raw_dict), cfg)
            base_toml = cfg_w5.render_base_toml(name)
            self.assertIn('architecture = "tiny_gpt_zh_v3"', base_toml)
            self.assertIn(f"v3-{name}-base", base_toml)

        # Invalid combination rejected
        with self.assertRaises(ValueError):
            ZhV3Config(vocab_size=96, context_length=32, d_model=64, d_emb=64, n_layers=2,
                       n_heads=2, n_kv_heads=1, d_ff=128, fused_qkv=True, qkv_conv_kernel=3)

        # Core ML stateless + kvbatch-v5 traced parity including B > 1 state output assertions
        for cfg_key in ("minimal_op", "hyb_qkv_mtp"):
            raw = ZhV3Decoder(_toy_configs()[cfg_key]).eval()
            dep_state, dep_cfg = raw.export_deployed_state_dict()
            model = ZhV3Decoder(ZhV3Config(**dep_cfg)).eval()
            model.load_state_dict(dep_state, strict=True)
            shape = zh_v3_coreml.V3StateShape.from_model(model)
            if cfg_key == "minimal_op":
                self.assertEqual(shape.conv_layers, 0)
                self.assertFalse(shape.has_qkv_conv)
                self.assertEqual(shape.state_output_names, ("new_key", "new_value"))
                self.assertEqual(model.parameter_breakdown()["pos_emb"], 32 * 64)
            zh_v3_coreml.trace_stateless(model)
            graphs = {f: zh_v3_coreml.trace_kv(model, f) for f in zh_v3_coreml.FUNCTIONS}
            ref = zh_v3_coreml.TorchReference(model)
            runner = zh_v3_coreml.TorchRunnerV3(model, kv="fp32", graphs=graphs)
            checks = zh_v3_coreml.run_checks(ref, runner, strict=True, variant="fp32kv")
            self.assertTrue(all(c["rows_outside_tolerance"] == 0 for c in checks), cfg_key)

        # Verify rerank_kl helper sequence logprob sums match cross_entropy
        logits = torch.randn(3, 5, 16)
        labels = torch.tensor([[-100, 2, 3, -100, -100], [1, 4, 5, 6, 7], [-100, -100, 8, 9, -100]])
        sums = train_v3_inc_kl._seq_logprob_sums(logits, labels)
        lp = torch.nn.functional.log_softmax(logits, dim=-1)
        for i in range(3):
            want = sum(float(lp[i, t, labels[i, t]]) for t in range(5) if labels[i, t] != -100)
            self.assertAlmostEqual(float(sums[i]), want, places=4)

        # Verify gated / lam=0 rescore logic in TrajectoryDecoder
        class _DummySp:
            def encode(self, s):
                return [10 + (ord(c) % 20) for c in s]

        class _DummyIdx:
            def reachable(self, k):
                return [True] * (len(k) + 1)

        class _DummyBe:
            device = "cpu"
            model = None

        orig_search = zh_inc_search.search_step
        orig_rescore = zh_inc_search._rescore_candidates
        calls: list[list[str]] = []
        try:
            def _fake_search(*_a, **_kw):
                return [(f"c{i}", -0.2 * i, (10 + i,)) for i in range(6)], {
                    "prefill_toks": 4, "decode_calls": 2, "decode_rows": 8,
                }
            def _fake_rescore(_m, _sp, _ctx, cands, _dev):
                calls.append(list(cands))
                return [-0.1 * i for i in range(len(cands))], len(cands) * 2
            zh_inc_search.search_step = _fake_search
            zh_inc_search._rescore_candidates = _fake_rescore

            # lam=0 skips rescore entirely
            pol0 = zh_inc_search.named_policy("inc_kl_r2_cons_s7_lam0")
            dec0 = zh_inc_search.TrajectoryDecoder(_DummyBe(), _DummySp(), _DummyIdx(), pol0, "", {}, set(), set(), cont_id=37)
            _, st0 = dec0.step("ab")
            self.assertEqual(len(calls), 0)
            self.assertEqual(st0["rescore_toks"], 0)
            self.assertEqual(st0["rescore_called"], 0)

            # g4 truncates to top-4 when gap < 3.5
            pol_g4 = zh_inc_search.named_policy("inc_kl_r2_cons_s7_b12_g4")
            dec_g4 = zh_inc_search.TrajectoryDecoder(_DummyBe(), _DummySp(), _DummyIdx(), pol_g4, "", {}, set(), set(), cont_id=37)
            _, st_g4 = dec_g4.step("ab")
            self.assertEqual(len(calls), 1)
            self.assertEqual(len(calls[0]), 4)
            self.assertEqual(st_g4["rescore_called"], 1)

            # Large margin skips rescore
            def _fake_wide(*_a, **_kw):
                return [("best", -0.1, (10,)), ("second", -5.0, (11,))], {
                    "prefill_toks": 4, "decode_calls": 2, "decode_rows": 8,
                }
            zh_inc_search.search_step = _fake_wide
            _, st_skip = dec_g4.step("ab")
            self.assertEqual(len(calls), 1)
            self.assertEqual(st_skip["rescore_called"], 0)
        finally:
            zh_inc_search.search_step = orig_search
            zh_inc_search._rescore_candidates = orig_rescore

    def test_wave6_configs_d384_coreml_parity_and_axis_int8(self):
        self.assertEqual(len(cfg_w6.ARMS), 8)
        for name, cfg in cfg_w6.ARMS.items():
            deployed = deployed_parameter_count_for(cfg)
            self.assertGreater(deployed, 15_000_000, name)
            self.assertLess(deployed, 19_000_000, name)
            self.assertEqual(cfg.d_model % 64, 0, name)
            self.assertEqual(cfg.d_emb % 64, 0, name)
            self.assertEqual(cfg.d_ff % 64, 0, name)
            self.assertTrue(cfg.fused_qkv and cfg.fused_ffn, name)
            self.assertEqual(cfg.pos_encoding, "rope", name)
            self.assertTrue(cfg.qk_norm, name)
            self.assertEqual(zh_v3_coreml.V3StateShape.from_config(cfg).conv_layers, 0, name)
            raw_dict = {k: list(v) if isinstance(v, tuple) else v for k, v in cfg.__dict__.items()}
            self.assertEqual(ZhV3Config(**raw_dict), cfg)
            base_toml = cfg_w6.render_base_toml(name)
            self.assertIn('architecture = "tiny_gpt_zh_v3"', base_toml)
            self.assertIn(f"v3-{name}-base", base_toml)

        # Toy 6:1 MQA d=192 Core ML parity + axis=0/1 fake-INT8 tying preservation
        cfg6 = ZhV3Config(
            vocab_size=96, context_length=32, d_model=192, d_emb=192, n_layers=3,
            n_heads=6, n_kv_heads=1, d_ff=384,
            fused_qkv=True, fused_ffn=True, pos_encoding="rope", qk_norm=True,
        )
        m6 = ZhV3Decoder(cfg6).eval()
        shape6 = zh_v3_coreml.V3StateShape.from_model(m6)
        self.assertEqual(shape6.conv_layers, 0)
        self.assertFalse(shape6.has_qkv_conv)
        zh_v3_coreml.trace_stateless(m6)
        graphs6 = {f: zh_v3_coreml.trace_kv(m6, f) for f in zh_v3_coreml.FUNCTIONS}
        checks6 = zh_v3_coreml.run_checks(
            zh_v3_coreml.TorchReference(m6),
            zh_v3_coreml.TorchRunnerV3(m6, kv="fp32", graphs=graphs6),
            strict=True,
            variant="fp32kv",
        )
        self.assertTrue(all(c["rows_outside_tolerance"] == 0 for c in checks6))

        for ax in (0, 1):
            mq = clone_fake_int8_b32(m6, block_size=32, quantize_conv=False, axis=ax)
            self.assertIs(mq.lm_head.weight, mq.token_embedding.weight)

        pol_b10 = zh_inc_search.named_policy("inc_kl_r2_cons_s7_b10_g4_m25")
        self.assertEqual(pol_b10.beam, 10)
        self.assertEqual(pol_b10.rescore_top_k, 4)
        self.assertEqual(pol_b10.rescore_skip_margin, 2.5)


if __name__ == "__main__":
    unittest.main()
