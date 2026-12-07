"""Slot replacement for the zh new-word augmentation: forced readings, slot tagging, replacement, lexicon,
mode = "slot" stores, and byte identity of the other modes."""
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest
import warnings

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore", category=UserWarning)

import zh_slot_fixture as F  # noqa: E402
from vimeml.posttraining.zh_pinyin import Pinyin  # noqa: E402
from vimeml.posttraining.zh_readings import ReadingTable  # noqa: E402

HAVE_JIEBA = importlib.util.find_spec("jieba") is not None
HAVE_BUILD = (HAVE_JIEBA and F.TOKENIZER.exists() and importlib.util.find_spec("sentencepiece") is not None
              and importlib.util.find_spec("pyarrow") is not None)
# Store digests of the fake export (default mode) from the code before slot mode existed,
# with sentencepiece 0.2.1 (later versions break encoding ties differently).
DEFAULT_DIGEST = "7c2425b806d357c2b4e6d4ce70746c4b3ea2d4efc31188eb476a3e1495cff1b5"
SLOT_DIGEST = "bba7b8bd95df917dcec311b097ddfd9d53e72a5b185e2a434879b2707893122d"
SETTINGS = {"f_rare": 3, "min_count": 1, "common_reading_share": 0.05, "title_share": 0.1,
            "single_given_share": 0.3, "given_min_count": 1, "given_max": 1500, "eval_names": 3,
            "name_seed": "zh-slot-test-names"}


def store_digest(manifest):
    files = {s: {k: v["files"] for k, v in stores.items()} for s, stores in manifest["stores"].items()}
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


class Tiny(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dict_path = Path(cls.tmp.name) / "dict.yaml"
        cls.dict_sha = F.write_dictionary(cls.dict_path)
        cls.table = ReadingTable(cls.dict_path)
        cls.pinyin = Pinyin(F.config(cls.tmp.name, cls.dict_sha)["sample"], cls.table)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()


class ForcedSegmentTest(Tiny):
    def test_no_forced_is_unchanged(self):
        for text in ("我们今天在北京见到了张伟老师", "陈敏在杭州的一个科技公司开会", "中国银行的软件很大"):
            self.assertEqual(self.table.segment(text), self.table.segment(text, ()))

    def test_forced_word_outside_dictionary(self):
        run = "王敏华老师"                      # 王敏华 is no dictionary word
        got = self.table.segment(run, [(0, 3, ["wang", "min", "hua"])])
        self.assertEqual(got[0], (0, 3, ["wang", "min", "hua"]))
        self.assertEqual(got[1], (3, 5, ["lao", "shi"]))

    def test_no_word_crosses_a_forced_end(self):
        run = "北京见到"                        # 北京 and 见到 are words; force 京见
        got = self.table.segment(run, [(1, 3, ["jing", "jian"])])
        self.assertEqual([(a, b) for a, b, _ in got], [(0, 1), (1, 3), (3, 4)])

    def test_bad_forced(self):
        with self.assertRaises(ValueError):
            self.table.segment("北京见到", [(0, 2, ["bei"])])
        with self.assertRaises(ValueError):
            self.table.segment("北京见到", [(0, 2, ["bei", "jing"]), (1, 3, ["jing", "jian"])])

    def test_sample_keys_follow_forced_readings(self):
        text = "我们今天见到了单敏华老师。"
        start = text.index("单敏华")
        forced = [(start, start + 3, ["shan", "min", "hua"])]
        for seed in range(60):
            rng = random.Random(seed)
            kind = ("full", "mixed", "initials")[seed % 3]
            got = self.pinyin.sample(rng, text, kind, (start, start + 3), forced)
            if got is None:
                continue
            _, keys, output, info = got
            self.assertIn("单敏华", output)
            offset = output.index("单敏华")
            units = info["units"][offset:offset + 3]
            for unit, syllable in zip(units, ["shan", "min", "hua"]):
                self.assertTrue(syllable.startswith(unit) if kind != "full" else unit == syllable, (kind, units))
            self.assertEqual(keys.replace("'", ""), "".join(info["units"]))
            if kind == "full":
                self.assertIn("shanminhua", keys.replace("'", ""))


@unittest.skipUnless(HAVE_JIEBA, "jieba missing")
class SlotTest(Tiny):
    def test_find_and_group(self):
        from vimeml.posttraining import zh_slot as S
        text = "我们今天在北京见到了张伟老师。张伟说明天去上海。"
        groups = S.groups(text, S.find_slots(text, self.table, frozenset({"老师"})))
        by = {w: (c, spans) for w, c, spans in groups}
        self.assertEqual(by["张伟"][0], "PER")
        self.assertEqual(len(by["张伟"][1]), 2)
        self.assertEqual(by["北京"][0], "LOC")
        self.assertEqual(by["上海"][0], "LOC")
        self.assertNotIn("老师", by)                 # a common noun is no slot
        for word, _, spans in groups:
            for a, b in spans:
                self.assertEqual(text[a:b], word)

    def test_untagged_occurrence_blocks_word(self):
        from vimeml.posttraining import zh_slot as S
        slots = [S.Slot(0, 2, "北京", "LOC")]
        self.assertEqual(S.groups("北京北京", slots), [])

    def test_replace_is_consistent(self):
        from vimeml.posttraining import zh_slot as S
        text = "我们今天在北京见到了张伟老师。张伟说明天去上海。"
        groups = S.groups(text, S.find_slots(text, self.table, frozenset({"老师"})))
        counts = {("PER", "张伟"): 9, ("PER", "陈敏"): 4, ("LOC", "西湖"): 2, ("LOC", "杭州"): 5,
                  ("LOC", "北京"): 8, ("LOC", "上海"): 8, ("ORG", "中国银行"): 3, ("N", "软件"): 1}
        lexicon = S.SlotLexicon(S.build_lexicon(counts, self.table, SETTINGS), "train", 0.7)
        seen = 0
        for seed in range(40):
            got = S.replace(random.Random(seed), text, groups, lexicon, 2)
            if got is None:
                continue
            new, forced, occurrences, replaced = got
            seen += 1
            self.assertLessEqual(len(replaced), 2)
            for start, end, syllables in forced:
                self.assertEqual(len(syllables), end - start)
            for _, _, old, word in replaced:
                self.assertNotIn(old, new)
                self.assertEqual(new.count(word), text.count(old))
            news = {}
            for start, end, index in occurrences:
                news.setdefault(index, set()).add(new[start:end])
            self.assertTrue(all(len(v) == 1 for v in news.values()))
            self.assertTrue(new.endswith("。") and "说明天去" in new)
        self.assertGreater(seen, 20)

    def test_lexicon_holds_out_eval(self):
        from vimeml.posttraining import zh_slot as S
        counts = {("LOC", w): 5 for w in ("北京", "上海", "杭州", "西湖")}
        counts.update({("PER", "张伟"): 9, ("PER", "陈敏"): 6, ("PER", "李华"): 4, ("PER", "刘芳"): 3})
        data = S.build_lexicon(counts, self.table, SETTINGS)
        held = {w for c in data["classes"].values() for w, _, _ in c["eval"]} | {n for n, _ in data["names"]["eval"]}
        for name, _ in data["names"]["eval"]:
            self.assertNotIn(name, ("张伟", "陈敏", "李华", "刘芳"))
            self.assertNotIn(name, self.table.words)
        train = S.SlotLexicon(data, "train")
        rng = random.Random(3)
        for _ in range(500):
            for cls in ("PER", "LOC"):
                got = train.draw(rng, cls)
                if got:
                    self.assertNotIn(got[0], held)
                    self.assertEqual(len(got[1]), len(got[0]))
        self.assertEqual(S.word_reading(self.table, "行长", 0.05), None)     # 行 is ambiguous outside the dictionary
        self.assertEqual(S.word_reading(self.table, "北京", 0.05), ["bei", "jing"])


@unittest.skipUnless(HAVE_JIEBA, "jieba missing")
class NewwordSetTest(Tiny):
    def test_records(self):
        import jieba
        from vimeml.benchmarks import newword_zh as N
        from vimeml.posttraining import zh_slot as S
        sys.path.insert(0, str(ROOT / "scripts/zh/benchmarks"))
        import prepare_pinyin_ime_zh as P
        texts = ["我们今天在北京见到了张伟", "张伟说明天去上海", "陈敏在杭州开会", "刘芳喜欢西湖", "王晓红和朋友吃饭"]
        rows = []
        for i, text in enumerate(texts):
            syllables = [x for _, _, r in self.table.segment(text) for x in r]
            rows.append({"id": f"r{i}", "text": text, "full_pinyin": " ".join(syllables)})
        counts = {("PER", w): 5 for w in ("张伟", "陈敏", "刘芳", "王晓红", "李华")}
        counts.update({("LOC", w): 1 for w in ("北京", "上海", "杭州", "西湖")})
        data = S.build_lexicon(counts, self.table, dict(SETTINGS, eval_names=5))
        for c in data["classes"].values():                 # every corpus word held out, so draws exist
            c["eval"] = [[w, r, "rare"] for w, r in c["rare"] + c["common"]] + c["eval"]
        lexicon = S.SlotLexicon(data, "eval", eval_tiers=("rare",))
        records, stats = N.build_records({"t": rows}, self.table, lexicon, jieba, 1, P.record)
        by = {r["id"]: r for r in records}
        self.assertTrue(any(r["subset"] == "b" for r in records))
        for r in records:
            self.assertEqual(len(r["full_pinyin"].split()), len(r["text"]))
            self.assertEqual(r["full_input"], r["full_pinyin"].replace(" ", ""))
            for s in r["slots"]:
                self.assertEqual(r["text"][s["start"]:s["end"]], s["word"])
            if r["subset"] == "b":
                a = by[f"nw-{r['cluster']}-a"]
                self.assertEqual(r["text"], a["text"])
                self.assertIn(a["slots"][0]["word"], r["infield"])
            if r["subset"] == "o":
                self.assertIn(r["text"], texts)
        row = {"id": "nw-r0-a", "input": "x", "text": records[0]["text"], "gen": [records[0]["text"], "错"],
               "genScores": [0.0, -1.0], "prior": [0.0, 0.0]}
        self.assertTrue(N.word_hit(row, records[0], 1.6))


@unittest.skipUnless(HAVE_BUILD, "jieba, sentencepiece, pyarrow or the zh-v13 tokenizer missing")
class BuildTest(unittest.TestCase):
    def test_default_mode_byte_identical(self):
        import sentencepiece
        if sentencepiece.__version__ != "0.2.1":
            self.skipTest("digest recorded with sentencepiece 0.2.1")
        from vimeml.posttraining.zh_pinyin_data import build
        with tempfile.TemporaryDirectory() as tmp:
            sha = F.write_dictionary(Path(tmp) / "dict.yaml")
            F.write_export(Path(tmp) / "export")
            manifest = build(F.config(tmp, sha), Path(tmp) / "export", Path(tmp) / "out", {"name": "fake"})
            self.assertEqual(store_digest(manifest), DEFAULT_DIGEST)

    def test_slot_mode_smoke(self):
        from vimeml.posttraining import zh_slot as S
        from vimeml.posttraining.zh_pinyin_data import SLOT_STORES, build, count
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            sha = F.write_dictionary(tmp / "dict.yaml")
            F.write_export(tmp / "export")
            slot = {"lexicon": str(tmp / "lexicon.json"), "lexicon_sha256": "", "slot_probability": 0.9,
                    "rare_share": 0.7, "max_slots": 2, "document_share": 1.0}
            config = F.config(tmp, sha, mode="slot", slot=slot)
            counts, stats = count(config, tmp / "export")
            self.assertGreater(counts["PER", "张伟"], 0)
            self.assertGreater(stats["slot_skipped_hant_documents"], 0)
            data = S.build_lexicon(counts, ReadingTable(tmp / "dict.yaml"), SETTINGS)
            (tmp / "lexicon.json").write_text(json.dumps(data, ensure_ascii=False), "utf-8")
            slot["lexicon_sha256"] = hashlib.sha256((tmp / "lexicon.json").read_bytes()).hexdigest()
            first = build(config, tmp / "export", tmp / "a", {"name": "fake"})
            second = build(config, tmp / "export", tmp / "b", {"name": "fake"})
            self.assertEqual(store_digest(first), SLOT_DIGEST)
            self.assertEqual(store_digest(first), store_digest(second))
            self.assertEqual(set(first["stores"]["train"]), set(SLOT_STORES))
            train = first["stats"]["train"]
            self.assertGreater(sum(first["stores"]["train"][k]["examples"] for k in SLOT_STORES), 0)
            self.assertGreater(sum(v for k, v in train.items() if k.startswith("slot_replaced_")), 0)
            self.assertIn("zh_slot.py", first["code_sha256"])
            self.assertIn("jieba", first["libraries"])
            held = {n for n, _ in data["names"]["eval"]}
            preview = [json.loads(x) for x in (tmp / "a" / "preview.jsonl").read_text("utf-8").splitlines()]
            for row in preview:
                for name in held:
                    self.assertNotIn(name, row.get("output", row.get("text", "")))

    def test_slot_reuse_mode_gates_and_partner_isolation(self):
        import numpy as np
        import pyarrow as pa
        import pyarrow.parquet as pq
        import sentencepiece as spm
        from vimeml.posttraining import zh_slot as S
        from vimeml.posttraining.zh_pinyin_data import SLOT_STORES, build, count
        from vimeml.training.joint_zh_pinyin import Store, shifted

        sp = spm.SentencePieceProcessor(model_file=str(F.TOKENIZER))
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            sha = F.write_dictionary(tmp / "dict.yaml")
            export = tmp / "export"
            F.write_export(export, count=64)
            # Add a validation-only marker sentence whose phrase only exists in validation.
            val_path = export / "validation/web-00000.parquet"
            vt = pq.read_table(val_path)
            ids = vt["id"].to_pylist() + ["val_only_marker_0"]
            texts = vt["text"].to_pylist() + ["安平昨天在学校边上散步，陈敏很喜欢这个地方。"]
            scripts = vt["script"].to_pylist() + ["hans"]
            pq.write_table(pa.table({"id": ids, "text": texts, "script": scripts}), val_path, row_group_size=8)

            slot_cnt = {"lexicon": str(tmp / "lexicon.json"), "lexicon_sha256": "", "slot_probability": 1.0,
                        "rare_share": 0.7, "max_slots": 2, "document_share": 1.0}
            counts, _ = count(F.config(tmp, sha, mode="slot", slot=slot_cnt), export)
            data = S.build_lexicon(counts, ReadingTable(tmp / "dict.yaml"), SETTINGS)
            (tmp / "lexicon.json").write_text(json.dumps(data, ensure_ascii=False), "utf-8")
            lex_sha = hashlib.sha256((tmp / "lexicon.json").read_bytes()).hexdigest()

            reuse_cfg = {
                "lexicon": str(tmp / "lexicon.json"),
                "lexicon_sha256": lex_sha,
                "slot_probability": 1.0,
                "max_slots": 2,
                "rare_share": 0.7,
                "document_share": 1.0,
                "reuse": True,
                "partner_share": 0.75,
                "classes": ["PER", "LOC", "ORG"],
            }
            cfg1 = F.config(tmp, sha, mode="slot", workers=1, row_groups_per_job=4, slot=reuse_cfg)
            cfg2 = F.config(tmp, sha, mode="slot", workers=2, row_groups_per_job=4, slot=reuse_cfg)
            m1 = build(cfg1, export, tmp / "a", {"name": "fake"})
            m2 = build(cfg2, export, tmp / "b", {"name": "fake"})
            self.assertEqual(store_digest(m1), store_digest(m2))

            train_stats = m1["stats"]["train"]
            self.assertGreater(train_stats.get("slot_reuse_source_in_paragraph", 0), 0)
            self.assertGreater(train_stats.get("slot_reuse_source_partner", 0), 0)
            self.assertEqual(train_stats.get("slot_reuse_class_TERM", 0), 0)
            self.assertEqual(
                train_stats["slot_context_reuse"],
                sum(m1["stores"]["train"][k]["examples"] for k in ("full", "mixed", "initials")),
            )
            self.assertGreater(train_stats.get("slot_reuse_mean_context_chars", 0), 0)
            self.assertGreater(train_stats.get("slot_reuse_mean_context_tokens", 0), 0)

            surnames = [s for s, _, _ in data["names"]["surnames"]]
            givens = [c for c, _, _ in data["names"]["given"]]
            synth_names = (
                {t + s for t in ("小", "老") for s in surnames if len(s) == 1}
                | {s + "总" for s in surnames if len(s) == 1}
                | {s + g for s in surnames for g in givens}
                | {s + g1 + g2 for s in surnames for g1 in givens for g2 in givens}
            )
            held_all = {n for n, _ in data["names"]["eval"]} | {
                w for c in data["classes"].values() for w, _, _ in c["eval"]
            }
            known_new = (synth_names - held_all) | {
                w for cls in ("LOC", "ORG") for t in ("common", "rare") for w, _ in data["classes"][cls][t]
            }

            for split in ("train", "validation"):
                for kind in ("full", "mixed", "initials"):
                    st = Store(tmp / "a" / kind, split)
                    self.assertGreater(len(st), 0)
                    for idx in range(len(st)):
                        seq, first = st.get(idx)
                        r_pos, o_pos = seq.index(5), seq.index(6)
                        ctx = sp.decode(seq[2:r_pos])
                        out = sp.decode(seq[first:-1])
                        if split == "validation":
                            self.assertNotIn("安平昨天在学校边上散步", ctx)
                        matched = [w for w in known_new if w in out]
                        self.assertTrue(any(w in ctx for w in matched), (kind, ctx, out))
                        for hw in held_all:
                            self.assertNotIn(hw, ctx)
                            self.assertNotIn(hw, out)

                pst = Store(tmp / "a" / "plain", split)
                self.assertGreater(len(pst), 0)
                for idx in range(len(pst)):
                    seq, first = pst.get(idx)
                    self.assertGreater(first, 1)
                    ex = shifted(seq, first, crop=3)
                    self.assertEqual(ex["labels"][: first - 1], [-100] * (first - 1))
                    self.assertEqual(ex["labels"][first - 1 :], seq[first:])
                    prefix_txt = sp.decode(seq[1:first])
                    suffix_txt = sp.decode([t for t in seq[first:] if t != 3])
                    self.assertTrue(any(w in prefix_txt and w in suffix_txt for w in known_new), (prefix_txt, suffix_txt))
                    for hw in held_all:
                        self.assertNotIn(hw, prefix_txt + suffix_txt)

            preview = [json.loads(x) for x in (tmp / "a/preview.jsonl").read_text("utf-8").splitlines()]
            self.assertGreater(len(preview), 0)
            for row in preview:
                blob = row.get("text", "") + row.get("context", "") + row.get("output", "")
                for hw in held_all:
                    self.assertNotIn(hw, blob)


if __name__ == "__main__":
    unittest.main()
