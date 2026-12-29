"""Unit tests for vimeml-zh-v3-20m confirmation decision logic and policy aliases."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vimeml.benchmarks import zh_v3_20m_confirm as C  # noqa: E402
from vimeml.deployment import zh_inc_search as Z  # noqa: E402


class TestZhV320mConfirm(unittest.TestCase):
    def test_v3_policy_aliases_match_inc_definitions(self) -> None:
        pairs = [
            ("v3_cons_s6", "inc_kl_r2_cons_s6"),
            ("v3_cons_s7", "inc_kl_r2_cons_s7"),
            ("v3_s7_b12_g4", "inc_kl_r2_cons_s7_b12_g4"),
            ("v3_s6_b12_g4", "inc_kl_r2_cons_s6_b12_g4"),
        ]
        for alias, target in pairs:
            pa, pt = Z.named_policy(alias), Z.named_policy(target)
            self.assertEqual(pa.beam, pt.beam)
            self.assertEqual(pa.max_active_syls, pt.max_active_syls)
            self.assertEqual(pa.cont_bias, pt.cont_bias)
            self.assertEqual(pa.rescore_top_k, pt.rescore_top_k)
            self.assertEqual(pa.rescore_skip_margin, pt.rescore_skip_margin)

    def test_decide_pass_and_fail_cases(self) -> None:
        flips_ok = {"net_flips": -1000, "p": 0.0001}
        flips_flat = {"net_flips": 10, "p": 0.8}
        flips_worse = {"net_flips": 400, "p": 0.01}
        top1_ok = {"diff": 0.1, "p": 0.8}
        top1_margin_ok = {"diff": -0.8, "p": 0.2}
        top1_margin_fail = {"diff": -1.8, "p": 0.01}
        top1_drop = {"diff": -2.0, "p": 0.001}
        gain_ok = {"diff": 4.5, "p": 0.0001}
        std_ok = {"top1": {"net": 2, "exact_mcnemar_p": 0.5}}
        std_drop = {"top1": {"net": -15, "exact_mcnemar_p": 0.01}}

        passed = C.decide(
            flips_ok, flips_ok,
            top1_ok, flips_flat,
            top1_ok, top1_margin_ok,
            top1_ok, top1_ok,
            top1_ok, gain_ok,
            top1_ok, std_ok, std_ok,
        )
        self.assertTrue(passed["passed"])

        # Fails when gated margin exceeds -1.5 pt
        failed_margin = C.decide(
            flips_ok, flips_ok,
            top1_ok, flips_flat,
            top1_ok, top1_margin_fail,
            top1_ok, top1_ok,
            top1_ok, gain_ok,
            top1_ok, std_ok, std_ok,
        )
        self.assertFalse(failed_margin["g2_online_g4_top1_margin_vs_inc"])
        self.assertFalse(failed_margin["passed"])

        # Fails when same-policy flips significantly increase vs inc-kl-r2
        failed_flips = C.decide(
            flips_ok, flips_ok,
            top1_ok, flips_worse,
            top1_ok, top1_margin_ok,
            top1_ok, top1_ok,
            top1_ok, gain_ok,
            top1_ok, std_ok, std_ok,
        )
        self.assertFalse(failed_flips["g1_online_s7_flips_no_increase_vs_inc"])
        self.assertFalse(failed_flips["passed"])

        # Fails when Standard blind drops significantly
        failed_std = C.decide(
            flips_ok, flips_ok,
            top1_ok, flips_flat,
            top1_ok, top1_margin_ok,
            top1_ok, top1_ok,
            top1_ok, gain_ok,
            top1_drop, std_drop, std_ok,
        )
        self.assertFalse(failed_std["g6_newword_o_no_drop_vs_inc"])
        self.assertFalse(failed_std["g7_standard_blind_no_drop_vs_v1"])
        self.assertFalse(failed_std["passed"])

    def test_sha_table_contains_registered_files(self) -> None:
        self.assertIn("artifacts/models/v3-w6_m9_d384_s2-inc/final.pt", C.SHA256)
        self.assertIn("artifacts/releases/vimeml-zh-v3-20m/inference/manifest.json", C.SHA256)
        for v in C.REUSED_ROWS.values():
            self.assertIn(v, C.SHA256)


if __name__ == "__main__":
    unittest.main()
