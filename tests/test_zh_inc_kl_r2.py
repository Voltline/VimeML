"""Lightweight pure-Python unit tests for incremental decoding and confirmation decision logic."""
import sys
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vimeml.benchmarks import zh_inc_kl_r2_confirm as C  # noqa: E402
from vimeml.deployment import zh_inc_search as Z  # noqa: E402


class TestZhIncSearch(unittest.TestCase):
    def test_min_syllable_cuts_prefers_full_syllables(self):
        syls = {"wo", "men", "wom", "en", "zh", "ni", "hao", "shi", "jie"}
        inits = {"w", "m", "n", "h", "s", "j", "zh"}
        self.assertEqual(Z.min_syllable_cuts("women", syls, inits), [2, 5])
        self.assertEqual(Z.min_syllable_cuts("ni'hao", syls, inits), [2, 6])
        self.assertEqual(Z.min_syllable_cuts("nihsj", syls, inits), [2, 3, 4, 5])

    def test_align_chars_to_keys_handles_apostrophe(self):
        cmap = {"你": {"ni", "n"}, "好": {"hao", "h"}, "啊": {"a"}}
        self.assertEqual(Z.align_chars_to_keys("nihao", "你好", cmap), [2, 5])
        self.assertEqual(Z.align_chars_to_keys("ni'hao", "你好", cmap), None)
        self.assertEqual(Z.align_chars_to_keys("n'a", "你啊", cmap), [1, 3])
        self.assertEqual(Z.align_chars_to_keys("n'h", "你好", cmap), None)
        self.assertEqual(Z.align_chars_to_keys("ni'a", "你啊", cmap), [2, 4])
        self.assertEqual(Z.align_chars_to_keys("nh", "你好", cmap), [1, 2])

    def test_trajectory_metrics(self):
        m = Z.trajectory_metrics("今天天气", ["今", "今天", "惊天", "今天", "今天天", "今天天气"])
        self.assertEqual(m["final_hit"], 1)
        self.assertEqual(m["transitions"], 5)
        self.assertEqual(m["flips_c1"], 2)  # 今天->惊天, 惊天->今天
        self.assertEqual(m["aba"], 1)       # 今 -> 惊 -> 今

    def test_snapshot_stack_decoder_rollback(self):
        class FakeInner:
            def __init__(self):
                self.committed_text = ""
                self.committed_key_pos = 0
                self.ctx_kv_ready = False
                self.prev_top1 = ""
                self.prev_tail_paths = []

            def step(self, keys):
                self.ctx_kv_ready = True
                if len(keys) >= 5 and self.committed_key_pos == 0:
                    self.committed_text = "我们"
                    self.committed_key_pos = 4
                self.prev_top1 = self.committed_text + f"[{keys[self.committed_key_pos:]}]"
                self.prev_tail_paths = [(len(keys),)]
                return self.prev_top1, {"decode_rows": 1}

        dec = Z.SnapshotStackDecoder(FakeInner())
        p1, _ = dec.step_to("wom")
        p2, _ = dec.step_to("women")
        p3, _ = dec.step_to("womenq")
        self.assertEqual(dec.inner.committed_text, "我们")
        self.assertEqual(p3, "我们[nq]")
        # Backspace across commit boundary back to "wom"
        p_back, _ = dec.step_to("wom")
        self.assertEqual(p_back, p1)
        self.assertEqual(dec.inner.committed_text, "")
        self.assertEqual(dec.inner.committed_key_pos, 0)
        # Re-type forward identically
        p_re, _ = dec.step_to("women")
        self.assertEqual(p_re, p2)

    def test_named_policies(self):
        p = Z.named_policy("inc_kl_r2_cons_s7")
        self.assertEqual(p.end_mode, "cont_or_eos")
        self.assertEqual(p.max_active_syls, 7)
        self.assertEqual(p.min_lookahead_syls, 3)
        self.assertFalse(p.allow_forced_commit)
        self.assertAlmostEqual(p.cont_bias, -0.6)
        self.assertAlmostEqual(p.hysteresis_eta, 0.6)


class TestZhIncConfirmationLogic(unittest.TestCase):
    def test_online_pairing_and_decision(self):
        base = [
            {"idx": 0, "id": "s1", "kind": "full", "input": "a", "final_hit": 1, "transitions": 4, "flips_c1": 2},
            {"idx": 1, "id": "s2", "kind": "mixed", "input": "b", "final_hit": 0, "transitions": 4, "flips_c1": 3},
        ]
        cand = [
            {"idx": 0, "id": "s1", "kind": "full", "input": "a", "final_hit": 1, "transitions": 4, "flips_c1": 1},
            {"idx": 1, "id": "s2", "kind": "mixed", "input": "b", "final_hit": 1, "transitions": 4, "flips_c1": 1},
        ]
        flips = C.online_flips_paired(base, cand, include_cluster_ids=True)
        self.assertEqual(flips["net_flips"], -3)
        self.assertEqual(flips["improved_cluster_ids"], ["s1", "s2"])
        self.assertEqual(flips["worsened_cluster_ids"], [])
        top1 = C.online_top1_paired(base, cand)
        self.assertEqual(top1["net"], 1)

        ok_flips = {"net_flips": -100, "p": 0.001}
        ok_top = {"diff": 0.1, "p": 0.5}
        gain_top = {"diff": 5.0, "p": 0.001}
        ok_std = {"top1": {"net": 1, "exact_mcnemar_p": 0.9}}
        dec = C.decide(ok_flips, ok_top, ok_top, ok_top, ok_top, gain_top, ok_top, ok_std, ok_std)
        self.assertTrue(dec["passed"])

        bad_std = {"top1": {"net": -20, "exact_mcnemar_p": 0.01}}
        dec_fail = C.decide(ok_flips, ok_top, ok_top, ok_top, ok_top, gain_top, ok_top, bad_std, ok_std)
        self.assertFalse(dec_fail["passed"])
        self.assertFalse(dec_fail["g6_standard_blind_no_drop_vs_v1"])

    def test_online_pairing_rejects_mismatch(self):
        base = [{"idx": 0, "id": "s1", "kind": "full", "input": "a", "final_hit": 1, "transitions": 2, "flips_c1": 0}]
        cand = [{"idx": 0, "id": "s2", "kind": "full", "input": "a", "final_hit": 1, "transitions": 2, "flips_c1": 0}]
        with self.assertRaises(ValueError):
            C.online_flips_paired(base, cand)


class TestUpdateHfReleaseZhV220M(unittest.TestCase):
    def _make_inputs(self, tmp: Path):
        import hashlib
        import json

        def sha(p: Path) -> str:
            return hashlib.sha256(p.read_bytes()).hexdigest()

        base = tmp / "base"
        for sub in ("200m/inference", "800m/inference", "readings"):
            (base / sub).mkdir(parents=True, exist_ok=True)
        (base / "200m/inference/model.pt").write_bytes(b"200m")
        (base / "800m/inference/model.pt").write_bytes(b"800m")
        (base / "readings/vime_pinyin.dict.yaml").write_text("ni\t1\n", encoding="utf-8")
        (base / "LICENSE").write_text("GPL-3.0\n", encoding="utf-8")
        (base / "LICENSE-EXCEPTION").write_text("Exception\n", encoding="utf-8")
        (base / "RELEASE.json").write_text(
            json.dumps({
                "format": "vimeml_hf_release_v1",
                "repo_id": "Voltline/vimeml-zh-v2",
                "license": "gpl-3.0-or-later",
                "model_version": "zh-v2",
                "models": {
                    "20m": {"release_name": "vimeml-zh-v2-20m", "arm": "rs-p05"},
                    "200m": {"release_name": "vimeml-zh-v2-200m", "arm": "zh200m-12k-pinyin-pt"},
                    "800m": {"release_name": "vimeml-zh-v2-800m", "arm": "zh800m-arch2-k4"},
                },
                "architecture": {"20m": "tiny_gpt_zh13", "200m": "tiny_gpt_zh200m", "800m": "tiny_gpt_zh800m_arch2"},
            }),
            encoding="utf-8",
        )

        inf = tmp / "inference"
        inf.mkdir()
        files = {}
        for name, data in (
            ("config.json", b"{}"),
            ("tokenizer.model", b"tok"),
            ("weights.pt", b"w"),
        ):
            p = inf / name
            p.write_bytes(data)
            files[name] = {"bytes": len(data), "sha256": sha(p)}
        tok_sha = files["tokenizer.model"]["sha256"]
        ckpt_sha = "1" * 64
        inf_manifest = inf / "manifest.json"
        inf_manifest.write_text(
            json.dumps({
                "status": "complete",
                "checkpoint_sha256": ckpt_sha,
                "tokenizer_identity": {"tokenizer_model_sha256": tok_sha},
                "files": files,
            }),
            encoding="utf-8",
        )
        bundle_sha = sha(inf_manifest)

        def make_coreml(name: str, b_sha: str, functions=None):
            d = tmp / name
            ml = d / "model.mlpackage"
            (ml / "Data/com.apple.CoreML/weights").mkdir(parents=True)
            (ml / "Manifest.json").write_text("{}", encoding="utf-8")
            (ml / "Data/com.apple.CoreML/model.mlmodel").write_bytes(b"m")
            (ml / "Data/com.apple.CoreML/weights/weight.bin").write_bytes(b"wb")
            m = {
                "recipe": "int8-b32",
                "bundle": {
                    "bundle_manifest_sha256": b_sha,
                    "checkpoint_sha256": ckpt_sha,
                    "tokenizer_sha256": tok_sha,
                },
            }
            if functions is not None:
                m["functions"] = {k: {} for k in functions}
            (d / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
            return d

        sl = make_coreml("stateless", bundle_sha)
        kv = make_coreml("kvbatch4", bundle_sha, ["logits", "scored", "score", "prefix"])
        return base, inf, sl, kv

    def _load_updater(self):
        import importlib.util

        script = ROOT / "scripts/zh/deployment/update_hf_release_zh_v2_20m.py"
        spec = importlib.util.spec_from_file_location("update_hf_release_zh_v2_20m", script)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def test_build_release_end_to_end(self):
        import json
        import tempfile

        mod = self._load_updater()
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            base, inf, sl, kv = self._make_inputs(tmp)
            out = tmp / "release"
            res = mod.build_release(
                repo_root=ROOT,
                base_dir=base,
                inference_dir=inf,
                stateless_coreml=sl,
                kvbatch4_coreml=kv,
                out_dir=out,
                allow_dirty=True,
                allow_custom_hashes=True,
            )
            self.assertGreater(res["verified_files"], 10)
            rel = json.loads((out / "RELEASE.json").read_text(encoding="utf-8"))
            self.assertEqual(rel["models"]["20m"]["arm"], "inc-kl-r2")
            self.assertEqual(rel["models"]["20m"]["previous"]["arm"], "rs-p05")
            self.assertEqual(rel["models"]["200m"]["arm"], "zh200m-12k-pinyin-pt")
            self.assertEqual(rel["models"]["800m"]["arm"], "zh800m-arch2-k4")
            ev = json.loads((out / "20m/evaluation/summary.json").read_text(encoding="utf-8"))
            self.assertTrue(ev["r2_test_and_blind_confirmation"]["decision"]["passed"])
            self.assertIn("h1_online_cons_s7_flips", ev["r2_test_and_blind_confirmation"])
            self.assertIn("--incremental", (out / "infer.py").read_text(encoding="utf-8"))

    def test_rejects_mismatched_coreml_bundle_sha(self):
        import json
        import tempfile

        mod = self._load_updater()
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            base, inf, sl, kv = self._make_inputs(tmp)
            mpath = kv / "manifest.json"
            m = json.loads(mpath.read_text(encoding="utf-8"))
            m["bundle"]["bundle_manifest_sha256"] = "0" * 64
            mpath.write_text(json.dumps(m), encoding="utf-8")
            with self.assertRaises(SystemExit):
                mod.build_release(
                    repo_root=ROOT,
                    base_dir=base,
                    inference_dir=inf,
                    stateless_coreml=sl,
                    kvbatch4_coreml=kv,
                    out_dir=tmp / "release",
                    allow_dirty=True,
                    allow_custom_hashes=True,
                )


if __name__ == "__main__":
    unittest.main()
