"""Unit tests for v3_s7_b12to8_g4 decaying-beam policy and confirmation decision logic."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vimeml.benchmarks import zh_v3_b12to8_confirm as C  # noqa: E402
from vimeml.deployment import zh_inc_search as Z  # noqa: E402
from vimeml.deployment import zh_search as ZS  # noqa: E402


class _DummySP:
    def encode(self, text: str) -> list[int]:
        return [10 + (ord(ch) % 20) for ch in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(chr(ord("a") + ((i - 10) % 20)) for i in ids)


class _DummyBackend:
    def __init__(self, vocab: int = 40):
        self.vocab = vocab

    def prefill(self, ids: list[int]):
        logits = np.linspace(-1.0, 1.0, self.vocab, dtype=np.float32)
        return logits, ("s", len(ids))

    def decode(self, toks: list[int], states: list):
        outs = np.stack([
            np.linspace(-1.0, 1.0, self.vocab, dtype=np.float32) + 0.01 * r
            for r in range(len(toks))
        ])
        return outs, [(s[0], s[1] + 1) for s in states]


class TestZhV3B12to8Confirm(unittest.TestCase):
    def test_policy_definitions(self) -> None:
        p_base = Z.named_policy("v3_s7_b12_g4")
        p_cand = Z.named_policy("v3_s7_b12to8_g4")
        p_inc = Z.named_policy("inc_kl_r2_cons_s7_b12to8_g4")
        self.assertEqual(p_base.tail_beam, 0)
        self.assertEqual(p_cand.beam, 12)
        self.assertEqual(p_cand.tail_beam, 8)
        self.assertEqual(p_inc.beam, 12)
        self.assertEqual(p_inc.tail_beam, 8)
        self.assertEqual(p_cand.rescore_top_k, p_base.rescore_top_k)
        self.assertEqual(p_cand.rescore_skip_margin, p_base.rescore_skip_margin)
        self.assertEqual(p_cand.max_active_syls, p_base.max_active_syls)
        self.assertEqual(p_cand.cont_bias, p_base.cont_bias)

    def test_search_step_tail_beam_shrinks_after_first_step(self) -> None:
        sp = _DummySP()
        by_sp = {"a": tuple(range(10, 26)), "b": tuple(range(10, 26))}
        index = ZS.Index(sp, None) if False else type("Idx", (), {
            "max_len": 1,
            "by_spelling": by_sp,
            "reachable": lambda self, keys: [True] * (len(keys) + 1),
        })()
        backend = _DummyBackend()
        _, st_full = Z.search_step(
            backend, sp, index, "ab", end_mode="eos", beam=12, tail_beam=0, topk=5
        )
        _, st_decay = Z.search_step(
            backend, sp, index, "ab", end_mode="eos", beam=12, tail_beam=8, topk=5
        )
        # Position 1 keeps 12; position 2 keeps 8 when tail_beam=8.
        self.assertEqual(st_full["decode_rows"], 24)
        self.assertEqual(st_decay["decode_rows"], 20)

    def test_decide_pass_and_fail_cases(self) -> None:
        flips_ok = {"net_flips": -450, "p": 0.01}
        flips_flat = {"net_flips": 15, "p": 0.7}
        flips_worse = {"net_flips": 300, "p": 0.02}
        top1_ok = {"diff": -0.05, "p": 0.7}
        top1_margin_fail = {"diff": -0.55, "p": 0.2}
        top1_sig_drop = {"diff": -0.45, "p": 0.01}

        passed = C.decide(26.0, flips_ok, top1_ok, flips_flat, top1_ok)
        self.assertTrue(passed["passed"])

        fail_rows = C.decide(18.0, flips_ok, top1_ok, flips_flat, top1_ok)
        self.assertFalse(fail_rows["h1a_rows_reduced_ge_20pct_vs_b12g4"])
        self.assertFalse(fail_rows["passed"])

        fail_margin = C.decide(26.0, flips_ok, top1_margin_fail, flips_flat, top1_ok)
        self.assertFalse(fail_margin["g1b_top1_margin_vs_b12g4"])
        self.assertFalse(fail_margin["passed"])

        fail_sig = C.decide(26.0, flips_ok, top1_sig_drop, flips_flat, top1_ok)
        self.assertFalse(fail_sig["g1a_top1_no_drop_vs_b12g4"])
        self.assertFalse(fail_sig["passed"])

        fail_flips = C.decide(26.0, flips_ok, top1_ok, flips_worse, top1_ok)
        self.assertFalse(fail_flips["g2_flips_no_increase_vs_b12g4"])
        self.assertFalse(fail_flips["passed"])

        fail_rs = C.decide(26.0, flips_ok, top1_ok, flips_flat, top1_sig_drop)
        self.assertFalse(fail_rs["g3_top1_no_drop_vs_rs_p05"])
        self.assertFalse(fail_rs["passed"])

    def test_sha_table_contains_registered_files(self) -> None:
        self.assertIn("artifacts/models/v3-w6_m9_d384_s2-inc/final.pt", C.SHA256)
        self.assertIn("outputs/benchmarks/zh-v3-20m-confirmation/run-01/summary.json", C.SHA256)
        for v in C.REUSED_ROWS.values():
            self.assertIn(v, C.SHA256)


if __name__ == "__main__":
    unittest.main()
