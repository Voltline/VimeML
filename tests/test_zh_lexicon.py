"""Tests for lexicon-prompted training data, keystroke matcher, distractor exclusion, and budget trimming."""
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest
import warnings

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore", category=UserWarning)

import zh_slot_fixture as F  # noqa: E402
from vimeml.posttraining import zh_lexicon as L  # noqa: E402
from vimeml.posttraining.zh_readings import ReadingTable  # noqa: E402

HAVE_JIEBA = importlib.util.find_spec("jieba") is not None
HAVE_BUILD = (
    HAVE_JIEBA
    and F.TOKENIZER.exists()
    and importlib.util.find_spec("sentencepiece") is not None
    and importlib.util.find_spec("pyarrow") is not None
)
SETTINGS = {
    "f_rare": 3,
    "min_count": 1,
    "common_reading_share": 0.05,
    "title_share": 0.1,
    "single_given_share": 0.3,
    "given_min_count": 1,
    "given_max": 1500,
    "eval_names": 3,
    "name_seed": "zh-lex-test-names",
}


class LexiconMatcherTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dict_path = Path(cls.tmp.name) / "dict.yaml"
        cls.dict_sha = F.write_dictionary(cls.dict_path)
        cls.table = ReadingTable(cls.dict_path)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_full_syllable_boundary_and_abbreviations(self):
        entries = [
            ("上海", ["shang", "hai"]),
            ("你好", ["ni", "hao"]),
            ("张伟", ["zhang", "wei"]),
            ("西湖", ["xi", "hu"]),
        ]
        matcher = L.LexiconMatcher.from_entries(entries, self.table)
        # Full pinyin exact span matches without interior boundary false positives
        self.assertEqual(matcher.match("womenqushanghai"), ["上海"])
        self.assertNotIn("你好", matcher.match("shanghai"))
        # Boundary-aligned mixed and initials
        self.assertIn("张伟", matcher.match("jintianzhangwqu"))
        self.assertIn("张伟", matcher.match("jtzwqsh"))
        # Word cap enforced
        self.assertLessEqual(len(matcher.match("woshzhangweishanghaixihu", max_words=2)), 2)

    @unittest.skipUnless(HAVE_JIEBA, "jieba missing")
    def test_distractor_bank_excludes_eval_words(self):
        from vimeml.posttraining import zh_slot as S

        counts = {("LOC", w): 5 for w in ("北京", "上海", "杭州", "西湖")}
        counts.update({("PER", "张伟"): 9, ("PER", "陈敏"): 6, ("PER", "李华"): 4, ("PER", "刘芳"): 3})
        data = S.build_lexicon(counts, self.table, SETTINGS)
        eval_words = {w for c in data["classes"].values() for w, _, _ in c["eval"]} | {
            n for n, _ in data["names"]["eval"]
        }
        bank = L.DistractorBank(self.table, data)
        for words in bank.by_syls.values():
            for w in words:
                self.assertNotIn(w, eval_words)
        for pairs in bank.by_inits.values():
            for w, _ in pairs:
                self.assertNotIn(w, eval_words)

    @unittest.skipUnless(F.TOKENIZER.exists() and importlib.util.find_spec("sentencepiece") is not None, "tokenizer missing")
    def test_header_roundtrip_and_left_context_trim(self):
        import sentencepiece as spm

        sp = spm.SentencePieceProcessor(model_file=str(F.TOKENIZER))
        for ctx in ("", "我们今天去了"):
            full, htoks, removed = L.prompt_context(sp, ["西湖", "杭州"], ctx, budget=12)
            self.assertGreater(htoks, 0)
            self.assertEqual(removed, 0)
            self.assertTrue(full.startswith("\x1e西湖\x1f杭州\x1e"))
            ids_pref = sp.encode(full)
            ids_both = sp.encode(full + "北京")
            self.assertEqual(ids_both[: len(ids_pref)], ids_pref)
            self.assertEqual(sp.decode(ids_both), full + "北京")
        # Tight budget drops context from left before dropping header words
        tight, htoks, removed = L.prompt_context(sp, ["西湖"], "今天天气真好我们一起去", budget=6)
        self.assertGreater(htoks, 0)
        self.assertGreater(removed, 0)
        self.assertTrue(tight.startswith("\x1e西湖\x1e"))
        self.assertLessEqual(len(sp.encode(tight)), 6)


@unittest.skipUnless(HAVE_BUILD, "jieba, sentencepiece, pyarrow or tokenizer missing")
class LexiconStoreBuildTest(unittest.TestCase):
    def test_lexicon_mode_smoke_and_header_masking(self):
        from vimeml.posttraining import zh_slot as S
        from vimeml.posttraining.zh_pinyin_data import LEXICON_STORES, build, count
        from vimeml.training.joint_zh_pinyin import Store, shifted

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            sha = F.write_dictionary(tmp / "dict.yaml")
            F.write_export(tmp / "export", count=48)
            base_cfg = F.config(tmp, sha)
            counts, _ = count(dict(base_cfg, slot={"document_share": 1.0}), tmp / "export")
            data = S.build_lexicon(counts, ReadingTable(tmp / "dict.yaml"), SETTINGS)
            (tmp / "lexicon.json").write_text(json.dumps(data, ensure_ascii=False), "utf-8")
            lex_sha = hashlib.sha256((tmp / "lexicon.json").read_bytes()).hexdigest()
            lex_cfg = {
                "lexicon": str(tmp / "lexicon.json"),
                "lexicon_sha256": lex_sha,
                "slot_hit_share": 0.40,
                "real_hit_share": 0.25,
                "noise_only_share": 0.35,
                "max_slots": 2,
                "rare_share": 0.7,
                "max_words": 4,
                "solo_probability": 0.20,
                "document_share": 1.0,
            }
            cfg = F.config(tmp, sha, mode="lexicon", lexicon=lex_cfg)
            m1 = build(cfg, tmp / "export", tmp / "a", {"name": "fake"})
            m2 = build(cfg, tmp / "export", tmp / "b", {"name": "fake"})
            self.assertEqual(m1["stores"], m2["stores"])
            self.assertEqual(set(m1["stores"]["train"]), set(LEXICON_STORES))
            self.assertIn("zh_lexicon.py", m1["code_sha256"])

            train_stats = m1["stats"]["train"]
            self.assertGreater(sum(v for k, v in train_stats.items() if k.endswith("_noise_only")), 0)
            self.assertGreater(sum(v for k, v in train_stats.items() if k.endswith("_real_hit") or k.endswith("_slot_hit")), 0)

            # Plain store masks header tokens (`first > 1`) in `shifted()`, preventing prefix-crop leakage
            plain_store = Store(tmp / "a/plain", "train")
            self.assertGreater(len(plain_store), 0)
            for idx in range(len(plain_store)):
                ids, first = plain_store.get(idx)
                self.assertEqual(ids[0], 2)
                self.assertGreater(first, 1)
                self.assertEqual(ids[1], 38)
                self.assertEqual(ids[first - 1], 38)
                ex = shifted(ids, first, crop=3)
                self.assertEqual(ex["input_ids"], ids[:-1])
                self.assertEqual(ex["labels"][: first - 1], [-100] * (first - 1))
                self.assertEqual(ex["labels"][first - 1 :], ids[first:])

            # Held-out eval names must never appear in outputs, and ZERO held-out eval words may appear in headers
            held = {n for n, _ in data["names"]["eval"]}
            eval_all = held | {w for c in data["classes"].values() for w, _, _ in c["eval"]}
            preview = [json.loads(x) for x in (tmp / "a/preview.jsonl").read_text("utf-8").splitlines()]
            self.assertGreater(len(preview), 0)
            for row in preview:
                is_plain = row.get("store") == "plain"
                target = row.get("text", "") if is_plain else row.get("output", "")
                for name in held:
                    self.assertNotIn(name, target)
                parts = (row.get("text", "") if is_plain else row.get("context", "")).split("\x1e")
                hdr = parts[1] if len(parts) >= 3 else ""
                for pw in filter(None, hdr.split("\x1f")):
                    self.assertNotIn(pw, eval_all)
                    self.assertFalse(S.is_eval(pw))


if __name__ == "__main__":
    unittest.main()
