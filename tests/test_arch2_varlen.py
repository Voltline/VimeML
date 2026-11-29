"""Arch2 1-D varlen decoder equivalence, checkpoint/optimizer roundtrip, and pass splitting."""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vimeml.training import arch2_varlen as AV  # noqa: E402
from vimeml.training import model_zh800m_arch2 as A  # noqa: E402
from vimeml.training.data import resolve_read_path  # noqa: E402
from vimeml.training.train import optimizer_for  # noqa: E402

SMALL = A.Arch2Config(
    vocab_size=97, context_length=32, d_model=48, n_heads=6, n_kv_heads=2,
    n_layers=3, d_ff=80, pack_length=64,
)


class FusedArch2EquivalenceTest(unittest.TestCase):
    def test_eager_forward_packed_grads_and_kv_cache_match_arch2(self):
        torch.manual_seed(11)
        ref = A.Arch2Decoder(SMALL).float()
        fused = AV.FusedArch2Decoder.from_arch2(ref).float()
        self.assertEqual(fused.parameter_count(), ref.parameter_count())
        self.assertEqual(fused.configuration(), ref.configuration())

        ids = torch.randint(1, 97, (2, 19))
        labels = torch.randint(0, 97, (2, 19))
        labels[:, :4] = -100
        weights = torch.full((2, 19), 0.25)
        torch.testing.assert_close(fused(ids), ref(ids), rtol=1e-6, atol=1e-6)

        seqs = [
            (torch.randint(1, 97, (17,)), torch.randint(0, 97, (17,))),
            (torch.randint(1, 97, (11,)), torch.randint(0, 97, (11,))),
        ]
        p_ids, p_lbl, p_seg, _ = A.pack(seqs, 64, 32)
        p_w = torch.where(p_lbl != -100, 0.5, 0.0)
        out_ref = ref(p_ids, p_lbl, token_weights=p_w, segments=p_seg)
        out_fused = fused(p_ids, p_lbl, token_weights=p_w, segments=p_seg)
        torch.testing.assert_close(out_fused["loss_sum"], out_ref["loss_sum"], rtol=1e-6, atol=1e-6)
        out_ref["loss_sum"].backward()
        out_fused["loss_sum"].backward()

        fused.eval()
        ref.eval()
        c_ref, c_fused = ref.new_cache(2), fused.new_cache(2)
        p1 = ref.forward_cached(ids[:, :7], c_ref)
        q1 = fused.forward_cached(ids[:, :7], c_fused)
        p2 = ref.forward_cached(ids[:, 7:], c_ref)
        q2 = fused.forward_cached(ids[:, 7:], c_fused)
        torch.testing.assert_close(torch.cat([q1, q2], 1), torch.cat([p1, p2], 1), rtol=1e-6, atol=1e-6)

        plain_reloaded = A.Arch2Decoder(SMALL).float()
        plain_reloaded.load_state_dict(fused.to_unfused_state_dict(cpu=True), strict=True)
        torch.testing.assert_close(plain_reloaded(ids), ref(ids), rtol=0.0, atol=0.0)

    def test_model_and_adamw_checkpoint_roundtrip(self):
        settings = {"learning_rate": 1e-3, "weight_decay": 0.1, "beta1": 0.9, "beta2": 0.95}
        torch.manual_seed(5)
        ref = A.Arch2Decoder(SMALL).float()
        fused = AV.FusedArch2Decoder.from_arch2(ref).float()
        opt_ref = optimizer_for(ref, settings, torch.device("cpu"))
        opt_fused = optimizer_for(fused, settings, torch.device("cpu"))

        # Step 0 empty optimizer state roundtrip
        empty_unfused = AV.unfuse_optimizer_state_dict(opt_fused.state_dict(), SMALL, cpu=True)
        opt_ref.load_state_dict(empty_unfused)
        self.assertEqual(empty_unfused["state"], {})
        self.assertEqual(AV.fuse_optimizer_state_dict(empty_unfused, SMALL)["state"], {})

        ids = torch.randint(1, 97, (3, 16))
        labels = torch.randint(0, 97, (3, 16))
        for _ in range(3):
            opt_ref.zero_grad(set_to_none=True)
            opt_fused.zero_grad(set_to_none=True)
            ref(ids, labels)["loss_sum"].backward()
            fused(ids, labels)["loss_sum"].backward()
            opt_ref.step()
            opt_fused.step()

        unfused_sd = fused.to_unfused_state_dict(cpu=True)
        unfused_opt = AV.unfuse_optimizer_state_dict(opt_fused.state_dict(), SMALL, cpu=True)
        shadow_ref = A.Arch2Decoder(SMALL).float()
        shadow_ref.load_state_dict(unfused_sd, strict=True)
        opt_shadow = optimizer_for(shadow_ref, settings, torch.device("cpu"))
        opt_shadow.load_state_dict(unfused_opt)

        # Resume reverse roundtrip into a fresh FusedArch2Decoder
        resumed = AV.FusedArch2Decoder(SMALL).float()
        resumed.load_from_unfused_state_dict(unfused_sd)
        opt_resumed = optimizer_for(resumed, settings, torch.device("cpu"))
        opt_resumed.load_state_dict(AV.fuse_optimizer_state_dict(unfused_opt, SMALL))

        # One more identical update across original fused, shadow unfused, and resumed fused
        for m, o in ((fused, opt_fused), (shadow_ref, opt_shadow), (resumed, opt_resumed)):
            o.zero_grad(set_to_none=True)
            m(ids, labels)["loss_sum"].backward()
            o.step()

        for (k1, v1), (k2, v2) in zip(fused.to_unfused_state_dict().items(), shadow_ref.state_dict().items()):
            self.assertEqual(k1, k2)
            torch.testing.assert_close(v1, v2, rtol=1e-6, atol=1e-6)
        for (k1, v1), (k2, v2) in zip(fused.state_dict().items(), resumed.state_dict().items()):
            self.assertEqual(k1, k2)
            torch.testing.assert_close(v1, v2, rtol=0.0, atol=0.0)

    def test_balanced_1d_pass_splitter_and_buckets(self):
        buckets = AV.make_active_buckets(81920, 2048)
        self.assertEqual(buckets[0], 2048)
        self.assertEqual(buckets[-1], 81920)
        self.assertEqual(len(buckets), 36)

        lm_lens = torch.tensor([120, 300, 512, 200], dtype=torch.int32)
        lm_samples = [
            {
                "input_ids": list(range(1, int(n) + 1)),
                "labels": list(range(2, int(n) + 2)),
            }
            for n in lm_lens
        ]
        lm = AV.Worker1DLMCollator()(lm_samples)
        py = {
            "ids": torch.arange(1, 301, dtype=torch.int64),
            "lbl": torch.cat([torch.full((50,), -100, dtype=torch.int64), torch.arange(51, 301, dtype=torch.int64)]),
            "pos": torch.cat([torch.arange(100), torch.arange(200)]).to(torch.int64),
            "kind": torch.cat([torch.ones(100), torch.full((200,), 2)]).to(torch.int64),
            "lens": torch.tensor([100, 200], dtype=torch.int32),
        }
        small_buckets = [512, 1024]
        passes = AV.split_and_pad_1d_passes(lm, py, n_kinds=3, max_pass_tokens=1024, active_buckets=small_buckets)
        self.assertEqual(len(passes), 2)
        self.assertEqual(sum(p["valid_T"] for p in passes), int(lm_lens.sum()) + 300)
        for p in passes:
            self.assertLessEqual(p["valid_T"], 1024)
            self.assertIn(p["T_b"], small_buckets)
            self.assertEqual(int(p["cu_valid"][-1].item()), p["valid_T"])
            self.assertEqual(int(p["tile_seg"].shape[0]), int(p["tile_off"].shape[0]))

    def test_resolve_read_path_optional_staging(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            orig = root / "artifacts" / "token-data" / "ds" / "train.tokens.bin"
            orig.parent.mkdir(parents=True)
            orig.write_bytes(b"orig")
            stage = root / "stage"
            staged = stage / "token-data" / "ds" / "train.tokens.bin"
            staged.parent.mkdir(parents=True)
            staged.write_bytes(b"stage")
            with mock.patch.dict(os.environ, {"VIMEML_STAGE_DIR": str(stage)}):
                self.assertEqual(resolve_read_path(orig).resolve(), staged.resolve())
                missing = root / "artifacts" / "token-data" / "ds" / "validation.tokens.bin"
                missing.write_bytes(b"val")
                self.assertEqual(resolve_read_path(missing), missing)

    def test_varlen_config_passes_build_plan_contract(self):
        import tomllib
        from vimeml.training.joint_zh200m import build_plan
        cfg_path = ROOT / "configs/zh/train-zh800m-arch2-k4-varlen.toml"
        cfg = tomllib.loads(cfg_path.read_text("utf-8"))
        manifest_path = ROOT / cfg["data_mixture"]["directory"] / "manifest.json"
        if not manifest_path.exists():
            self.skipTest("800M mixture artifacts not present")
        plan = build_plan(cfg, root=ROOT, verify_files=False)
        self.assertEqual(plan["stage"], "zh-800m-arch2")
        self.assertEqual(plan["settings"]["bucket_multiplier"], 64)
        self.assertEqual(plan["settings"]["max_steps"], 299741)
        self.assertEqual(plan["settings"]["milestone_steps"][:2], [14988, 29975])
        with self.assertRaisesRegex(ValueError, "max_pass_tokens"):
            bad = {**cfg, "runtime": {**cfg["runtime"], "max_pass_tokens": 10000}}
            build_plan(bad, root=ROOT, verify_files=False)


if __name__ == "__main__":
    unittest.main()
