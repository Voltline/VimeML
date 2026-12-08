"""Decision rules, preflight gating, and summary helpers of the rs-p05 test confirmation (synthetic rows only)."""
import json
import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vimeml.benchmarks import zh_newword_reuse_confirm as rc  # noqa: E402
from vimeml.benchmarks import zh_v2_confirm as v2  # noqa: E402


def flip(diff, p):
    return {"diff": diff, "p": p}


def make_pinyin_row(sid, kind, text, hit_top1=True, hit_top3=True):
    other = "替代句甲"
    other2 = "替代句乙"
    if hit_top1:
        gen = [text, other, other2]
        gen_scores = [0.0, -2.0, -3.0]
        prior = [0.0, -2.0, -3.0]
    elif hit_top3:
        gen = [other, text, other2]
        gen_scores = [0.0, -1.0, -3.0]
        prior = [0.0, -1.0, -3.0]
    else:
        gen = [other, other2, text]
        gen_scores = [0.0, -1.0, -5.0]
        prior = [0.0, -1.0, -5.0]
    return {
        "id": sid,
        "kind": kind,
        "input": f"k-{sid}-{kind}",
        "text": text,
        "gen": gen,
        "genScores": gen_scores,
        "prior": prior,
        "calls": 1,
        "rows": 3,
    }


class DecisionTest(unittest.TestCase):
    def test_passes_with_non_significant_guard_dips(self):
        got = rc.decide(flip(5.0, 0.0005), flip(-0.4, 0.45), flip(-0.2, 0.72), flip(0.1, 0.85))
        self.assertTrue(got["passed"])
        self.assertTrue(all(got.values()))

    def test_h1_requires_positive_significant_gain(self):
        self.assertFalse(rc.decide(flip(2.0, 0.08), flip(0.0, 1.0), flip(0.0, 1.0), flip(0.0, 1.0))["passed"])
        self.assertFalse(rc.decide(flip(-2.0, 0.01), flip(0.0, 1.0), flip(0.0, 1.0), flip(0.0, 1.0))["passed"])

    def test_each_guard_blocks_significant_loss(self):
        self.assertFalse(rc.decide(flip(5.0, 0.001), flip(-1.2, 0.04), flip(0.0, 1.0), flip(0.0, 1.0))["passed"])
        self.assertFalse(rc.decide(flip(5.0, 0.001), flip(0.0, 1.0), flip(-1.2, 0.04), flip(0.0, 1.0))["passed"])
        self.assertFalse(rc.decide(flip(5.0, 0.001), flip(0.0, 1.0), flip(0.0, 1.0), flip(-1.2, 0.04))["passed"])


class GatingAndLedgerTest(unittest.TestCase):
    def test_preflight_failure_leaves_consumption_unwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            judged_nw = tmp / rc.JUDGED_NEWWORD
            judged_col = tmp / rc.JUDGED_COLLOQ
            judged_nw.mkdir(parents=True)
            judged_col.mkdir(parents=True)
            nw_j = [make_pinyin_row(f"n{i}", "full", "甲乙丙丁", hit_top1=(i % 2 == 0)) for i in range(20)]
            col_j = [make_pinyin_row(f"c{i}", "full", "戊己庚辛", hit_top1=(i % 2 == 0)) for i in range(20)]
            (judged_nw / "rows.jsonl").write_text("\n".join(json.dumps(r) for r in nw_j) + "\n", encoding="utf-8")
            (judged_col / "rows.jsonl").write_text("\n".join(json.dumps(r) for r in col_j) + "\n", encoding="utf-8")

            def fake_run_tasks(root, tasks, device_spec="cuda"):
                for spec in tasks:
                    out = root / spec["out"]
                    out.mkdir(parents=True, exist_ok=True)
                    rows = [
                        make_pinyin_row(f"n{i}", "full", "甲乙丙丁", hit_top1=True)
                        for i in range(20)
                    ] if "preflight-newword" in spec["out"] else col_j
                    (out / "rows.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
                    (out / "meta.json").write_text("{}\n", encoding="utf-8")

            with mock.patch.object(rc, "check_identities"), \
                 mock.patch.object(rc, "check_committed", return_value={"path": rc.PLAN, "commit": "abc", "head": "abc"}), \
                 mock.patch.object(rc, "_run_tasks", side_effect=fake_run_tasks):
                with self.assertRaisesRegex(SystemExit, "preflight failed"):
                    rc.run(tmp, preflight_only=False)

            self.assertFalse((tmp / rc.BASE / "consumption.json").exists())
            preflight = json.loads((tmp / rc.BASE / "run-01/preflight.json").read_text("utf-8"))
            self.assertFalse(preflight["passed"])

    def test_finished_attempt_is_never_rerun(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            ledger = tmp / rc.BASE / "consumption.json"
            ledger.parent.mkdir(parents=True)
            ledger.write_text(json.dumps({"attempts": [{"directory": "run-01", "status": "finished"}]}), encoding="utf-8")
            with mock.patch.object(rc, "check_identities"), \
                 mock.patch.object(rc, "check_committed", return_value={"path": rc.PLAN, "commit": "abc", "head": "abc"}):
                with self.assertRaisesRegex(SystemExit, "already finished"):
                    rc.run(tmp)


class SummarySanitizationTest(unittest.TestCase):
    def test_summaries_emit_only_numbers_and_ids(self):
        secret_sentence = "独一无二的合成隐私句测试"
        secret_word = "独一无二"
        records = {
            "nw-c1-b": {
                "id": "nw-c1-b",
                "subset": "b",
                "cluster": "c1",
                "slots": [{"start": 0, "end": 4, "word": secret_word, "class": "PER"}],
            },
            "nw-c1-a": {
                "id": "nw-c1-a",
                "subset": "a",
                "cluster": "c1",
                "slots": [{"start": 0, "end": 4, "word": secret_word, "class": "PER"}],
            },
            "nw-c1-o": {
                "id": "nw-c1-o",
                "subset": "o",
                "cluster": "c1",
                "slots": [{"start": 0, "end": 4, "word": "原本词语", "class": "PER"}],
            },
        }
        runs = {
            "c40": [
                make_pinyin_row("nw-c1-b", "full", secret_sentence, hit_top1=False),
                make_pinyin_row("nw-c1-a", "full", secret_sentence, hit_top1=False),
                make_pinyin_row("nw-c1-o", "full", "原本词语的测试句", hit_top1=True),
            ],
            "nw-ctrl": [
                make_pinyin_row("nw-c1-b", "full", secret_sentence, hit_top1=False),
                make_pinyin_row("nw-c1-a", "full", secret_sentence, hit_top1=False),
                make_pinyin_row("nw-c1-o", "full", "原本词语的测试句", hit_top1=True),
            ],
            "rs-p05": [
                make_pinyin_row("nw-c1-b", "full", secret_sentence, hit_top1=True),
                make_pinyin_row("nw-c1-a", "full", secret_sentence, hit_top1=False),
                make_pinyin_row("nw-c1-o", "full", "原本词语的测试句", hit_top1=True),
            ],
            "rs-p05-s2": [
                make_pinyin_row("nw-c1-b", "full", secret_sentence, hit_top1=True),
                make_pinyin_row("nw-c1-a", "full", secret_sentence, hit_top1=False),
                make_pinyin_row("nw-c1-o", "full", "原本词语的测试句", hit_top1=True),
            ],
        }
        desc = rc.summarize_newword_descriptive(runs, records, v2.LAMBDA)
        py_desc = rc.summarize_pinyin_descriptive(runs, v2.LAMBDA)
        h1 = rc._newword_paired(
            [runs["c40"][0]], [runs["rs-p05"][0]], records, v2.LAMBDA, include_cluster_ids=True
        )
        blob = json.dumps({"desc": desc, "py_desc": py_desc, "h1": h1}, ensure_ascii=False)
        for leaked in (secret_sentence, secret_word, "原本词语", "替代句甲", "k-nw-c1-b"):
            self.assertNotIn(leaked, blob)
        self.assertEqual(h1["gained_cluster_ids"], ["c1"])
        self.assertEqual(desc["by_subset"]["rs-p05"]["b"]["rescored_top1"], 100.0)
        self.assertEqual(py_desc["table"]["rs-p05"]["all"]["rescored_top3"], 100.0)


if __name__ == "__main__":
    unittest.main()
