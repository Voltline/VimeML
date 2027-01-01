"""Unit tests for vimeml-ja-v7-20m confirmation decision logic and Core ML fixture wrapper."""
from pathlib import Path
import sys
import tempfile
import types
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/ja/deployment"))

from vimeml.benchmarks import ja_v7_20m_confirm as jc7  # noqa: E402
import coreml_ja_v7_20m as cja7  # noqa: E402


def _pair(diff, p):
    return {"diff": diff, "p": p}


class TestJaV7Confirm(unittest.TestCase):
    def test_decide_pass_and_h2_optional(self):
        d = jc7.decide(_pair(24, 0.002), _pair(4, 0.4), _pair(2, 0.7), _pair(4, 0.4))
        self.assertTrue(d["h1"])
        self.assertTrue(d["kana_lenient_not_below_c40"])
        self.assertTrue(d["colloq_lenient_not_below_c40"])
        self.assertFalse(d["h2"])
        self.assertTrue(d["passed"])
        self.assertEqual(d["mobile"], "vimeml-ja-v7-20m")

    def test_decide_guard_blocks_release(self):
        d = jc7.decide(_pair(20, 0.01), _pair(-12, 0.03), _pair(1, 0.9), _pair(-12, 0.03))
        self.assertTrue(d["h1"])
        self.assertFalse(d["kana_lenient_not_below_c40"])
        self.assertFalse(d["passed"])
        self.assertEqual(d["mobile"], "vimeml-ja-v6-20m")

    def test_decide_h1_fail_skips_h2(self):
        d = jc7.decide(_pair(5, 0.2), _pair(0, 1.0), _pair(0, 1.0), _pair(0, 1.0))
        self.assertFalse(d["h1"])
        self.assertIsNone(d["h2"])
        self.assertFalse(d["passed"])
        self.assertEqual(d["mobile"], "vimeml-ja-v6-20m")

    def test_committed_paths_exist(self):
        for rel in jc7.COMMITTED:
            self.assertTrue((ROOT / rel).is_file(), f"Missing committed path: {rel}")

    def test_run_fixture_arm_ja_redirects_and_restores_bundle_dir(self):
        seen = {}
        sentinel = lambda root, arm: root / "SENTINEL"  # noqa: E731
        fake_mod = types.ModuleType("coreml_zh_v3")
        fake_mod.bundle_dir = sentinel

        def fake_run(arm, pkg, stateless, out_dir):
            seen["bundle_dir_fn"] = fake_mod.bundle_dir
            seen["args"] = (arm, pkg, stateless, out_dir)
            return {"ok": True}

        fake_mod.run_fixture_arm = fake_run
        old = sys.modules.get("coreml_zh_v3")
        sys.modules["coreml_zh_v3"] = fake_mod
        try:
            with tempfile.TemporaryDirectory() as td:
                p = Path(td)
                res = cja7.run_fixture_arm_ja("jv7_m8_d384_s1", p / "pkg", p / "st", p / "out")
            self.assertEqual(res, {"ok": True})
            self.assertIs(seen["bundle_dir_fn"], cja7.bundle_dir)
            self.assertIs(fake_mod.bundle_dir, sentinel)
        finally:
            if old is None:
                sys.modules.pop("coreml_zh_v3", None)
            else:
                sys.modules["coreml_zh_v3"] = old


if __name__ == "__main__":
    unittest.main()
