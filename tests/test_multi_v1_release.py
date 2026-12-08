"""Unit tests for vimeml-multi-v1 desktop bundle export, trilingual search/decoding, confirmation logic, and release verification."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import sentencepiece as spm
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/multi/deployment"))

import export_multi_desktop_bundle as exporter  # noqa: E402
import build_hf_release_multi_v1 as hf_builder  # noqa: E402
from vimeml.benchmarks import multi_v1_confirm as mc  # noqa: E402
from vimeml.deployment import ja_search, zh_search  # noqa: E402
from vimeml.deployment.multi_v1 import (  # noqa: E402
    BOS_ID,
    EnglishPieceDecoder,
    FORMAT,
    MULTI_SPECIAL_IDS,
    PAD_ID,
    _log_softmax_np,
    load_ime_en_split,
    load_multi,
    multi_ja_search,
    multi_zh_search,
    summarize_en_per_item,
)
from vimeml.deployment.zh_torch_backend import ModelBatchBackend  # noqa: E402
from vimeml.training.model_zh800m_arch2 import Arch2Config, Arch2Decoder  # noqa: E402
from vimeml.training.zh_desktop import desktop_family  # noqa: E402


def _sha256(path):
    with Path(path).open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _train_synth_tokenizer(work_dir):
    corpus = work_dir / "tok_corpus.txt"
    lines = [
        "今天中午我们一起去吃饭吧",
        "おはようございます。きょうはいいてんきですね。",
        "あした 明日 あした",
        "Please review this PR before tomorrow.",
        "tomorrow morning is tomorrow",
        " ".join(list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")),
        "今 天 中 午 我 们 一 起 去 吃 饭 吧 明 天 好",
        "あ い う え お か き く け こ さ し す せ そ た ち つ て と な に ぬ ね の は ひ ふ へ ほ ま み む め も や ゆ よ ら り る れ ロ わ を ん",
    ] * 80
    corpus.write_text("\n".join(lines) + "\n", encoding="utf-8")
    prefix = work_dir / "multi320"
    spm.SentencePieceTrainer.train(
        input=str(corpus),
        model_prefix=str(prefix),
        model_type="unigram",
        vocab_size=512,
        character_coverage=1.0,
        byte_fallback=True,
        pad_id=0,
        unk_id=1,
        bos_id=2,
        eos_id=3,
        control_symbols=[
            "<CTX>", "<ZH_PY>", "<JA_KANA>", "<OUT>",
            "<RES_08>", "<RES_09>", "<RES_10>", "<RES_11>", "<RES_12>", "<RES_13>", "<RES_14>",
        ],
        user_defined_symbols=["\n"],
        split_by_whitespace=True,
        add_dummy_prefix=False,
        remove_extra_whitespaces=False,
        hard_vocab_limit=False,
        minloglevel=2,
    )
    return Path(f"{prefix}.model")


def _make_synth_checkpoint(work_dir, tok_path):
    sp = spm.SentencePieceProcessor(model_file=str(tok_path))
    torch.manual_seed(7)
    cfg = Arch2Config(
        vocab_size=sp.get_piece_size(),
        context_length=64,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_layers=2,
        d_ff=128,
        rope_theta=10000.0,
        norm_eps=1e-5,
        pack_length=128,
        dropout=0.0,
    )
    model = Arch2Decoder(cfg).float().eval()
    tok_sha = _sha256(tok_path)
    ckpt = work_dir / "final.pt"
    torch.save(
        {
            "format": FORMAT,
            "architecture": "arch2_decoder",
            "step": 42,
            "epoch": None,
            "model_config": {
                "vocab_size": cfg.vocab_size,
                "context_length": cfg.context_length,
                "d_model": cfg.d_model,
                "n_heads": cfg.n_heads,
                "n_kv_heads": cfg.n_kv_heads,
                "n_layers": cfg.n_layers,
                "d_ff": cfg.d_ff,
                "rope_theta": cfg.rope_theta,
                "norm_eps": cfg.norm_eps,
                "pack_length": cfg.pack_length,
                "dropout": cfg.dropout,
            },
            "tokenizer_identity": {
                "tokenizer_sha256": tok_sha,
                "tokenizer_model_sha256": tok_sha,
                "vocab_size": cfg.vocab_size,
                "special_ids": dict(MULTI_SPECIAL_IDS),
            },
            "config": {"name": "multi-synth"},
            "model": model.state_dict(),
        },
        ckpt,
    )
    return ckpt, sp


class _MockZhIndex:
    def __init__(self, mapping):
        self.by_spelling = mapping
        self.max_len = max(len(k) for k in mapping)

    def reachable(self, keys):
        n = len(keys)
        ok = [False] * (n + 1)
        ok[n] = True
        for i in range(n - 1, -1, -1):
            for j in range(i + 1, min(n, i + self.max_len) + 1):
                if ok[j] and keys[i:j] in self.by_spelling:
                    ok[i] = True
                    break
        return ok


class MultiV1ReleaseTest(unittest.TestCase):
    def test_bundle_export_search_and_en_decoder(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            tok_path = _train_synth_tokenizer(work)
            ckpt_path, sp = _make_synth_checkpoint(work, tok_path)

            header = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            self.assertEqual(desktop_family(header), (Arch2Config, Arch2Decoder))

            bundle_dir = work / "bundle/inference"
            manifest = exporter.export(ckpt_path, tok_path, bundle_dir, "vimeml-multi-v1-synth", device="cpu")
            self.assertEqual(manifest["format"], exporter.FORMAT)
            self.assertEqual(manifest["logits_check"]["max_abs_diff"], 0.0)
            self.assertEqual(manifest["logits_check"]["rows"], 3)

            model, sp_loaded, meta = load_multi(bundle_dir / "model.pt", bundle_dir / "tokenizer.model", device="cpu")
            self.assertEqual(meta["vocab_size"], sp.get_piece_size())
            self.assertEqual(meta["arm"], "multi-synth")

            backend = ModelBatchBackend(model, "cpu")
            # ZH search
            wo_id = sp_loaded.encode("我")[-1]
            zh_idx = _MockZhIndex({"wo": [wo_id]})
            ranked_zh, stats_zh = multi_zh_search(backend, sp_loaded, zh_idx, "wo", context="今天", beam=4, topk=3, limit=64)
            self.assertTrue(ranked_zh)
            self.assertIn("我", [t for t, _, _ in ranked_zh])
            self.assertGreater(stats_zh.calls, 0)

            # JA search: constrained + free fallback
            ashita_ids = [t for t in sp_loaded.encode("明日") if t >= 16]
            ja_idx = ja_search.KanaIndex({"あした": ashita_ids} if ashita_ids else {})
            if ashita_ids:
                ranked_ja, stats_ja = multi_ja_search(backend, sp_loaded, ja_idx, "あした", context="また", beam=4, topk=3, limit=64)
                self.assertTrue(ranked_ja)
                self.assertFalse(stats_ja.fallback)
            ranked_fb, stats_fb = multi_ja_search(backend, sp_loaded, ja_idx, "そんざいしない", context="また", beam=4, topk=3, limit=64, fallback_free=True)
            self.assertTrue(stats_fb.fallback)
            self.assertTrue(ranked_fb)

            # EN prefix decoder
            dec = EnglishPieceDecoder(sp_loaded, max_cont_steps=4)
            rlp, rst = backend.prefill([BOS_ID, *sp_loaded.encode("Please review this ")])
            preds = dec.search_from_root(backend, _log_softmax_np(rlp), rst, prefix="tom", topk=5, beam=8)
            self.assertTrue(all(w.lower().startswith("tom") for w in preds))

    def test_en_anti_contamination_and_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            bench = Path(tmp) / "ime-en-v1"
            for split in ("development", "test"):
                d = bench / split
                d.mkdir(parents=True)
                (d / "evaluation_items.json").write_text(
                    json.dumps([{"id": "1", "host": "h1", "doc_id": "d1", "track": "web", "rule_band": "mid",
                                 "left_context": "Please ", "target": "review", "probes": {"p1": "r", "p2": "re", "p50": "rev"}}]),
                    encoding="utf-8",
                )
            self.assertEqual(len(load_ime_en_split(bench, split="development")), 1)
            with self.assertRaises(ValueError):
                load_ime_en_split(bench, split="test", confirmation=None)
            self.assertEqual(len(load_ime_en_split(bench, split="test", confirmation={"path": "p", "commit": "c"})), 1)
            per_item = [{
                "id": "1", "host": "h1", "doc_id": "d1", "track": "web", "rule_band": "mid",
                "target_len": 6, "needed_chars": 2, "saved_chars": 4,
                "next_top1": False, "next_top3": True, "next_top5": True,
                "p1_top1": False, "p1_top3": True, "p2_top1": True, "p2_top3": True, "p50_top1": True, "p50_top3": True,
            }]
            summary = summarize_en_per_item(per_item)
            self.assertAlmostEqual(summary["overall"]["ksr"], 66.67)
            self.assertIn("web", summary["by_track"])

    def test_decision_tree_primary_and_kd_fallback(self):
        win = {"diff": 12, "p": 0.001}
        tie = {"diff": 1, "p": 0.65}
        drop = {"diff": -15, "p": 0.002}
        tests_1b = {
            "h1_zh_pinyin": win,
            "h1_ja_kana_vs_v42": win,
            "h1_en_ksr": win,
            "guard_zh_public_vs_zh_v2_20m": win,
            "guard_zh_colloq_vs_zh_v2_20m": tie,
            "guard_zh_standard_vs_zh_v1": tie,
            "guard_ja_kana_vs_ja_v6_20m": tie,
            "guard_ja_colloq_vs_ja_v6_20m": tie,
            "guard_ja_kana_vs_200m_ce": win,
            "guard_ja_colloq_vs_200m_ce": tie,
            "h2_ja_kana_over_ja_v6_200m": tie,
        }
        ext = {
            "zh_public_vs_rs": tie,
            "zh_colloq_vs_rs": tie,
            "zh_standard_vs_v1": tie,
            "ja_kana_vs_v42": win,
            "ja_kana_vs_c40": tie,
            "ja_colloq_vs_c40": tie,
            "en_vs_zero": win,
        }
        kd_ce_ok = {k: tie for k in ("zh_public", "zh_colloq", "ja_kana", "ja_colloq", "en_ksr")}
        en_ok = {"overall": {"ksr": 61.5}}

        d1 = mc.decide(tests_1b, ext, ext, kd_ce_ok, en_ok, en_ok)
        self.assertTrue(d1["passed_1b"])
        self.assertEqual(d1["ships_1b"], "multi-1b-32k")
        self.assertTrue(d1["passed_200m"])
        self.assertEqual(d1["ships_200m"], "multi-200m-32k-kd")

        # Fallback from 200m-kd to 200m-ce when a KD guard drops significantly
        kd_ce_fail = {**kd_ce_ok, "ja_kana": drop}
        d2 = mc.decide(tests_1b, ext, ext, kd_ce_fail, en_ok, en_ok)
        self.assertFalse(d2["200m_kd"]["passed"])
        self.assertTrue(d2["200m_ce"]["passed"])
        self.assertTrue(d2["passed_200m"])
        self.assertEqual(d2["ships_200m"], "multi-200m-32k")

        # Failure on a 1b primary hypothesis blocks 1b shipping and suppresses h2 claims
        tests_1b_fail = {**tests_1b, "h1_en_ksr": tie}
        d3 = mc.decide(tests_1b_fail, ext, ext, kd_ce_ok, en_ok, en_ok)
        self.assertFalse(d3["passed_1b"])
        self.assertIsNone(d3["ships_1b"])
        self.assertIsNone(d3["1b"]["h2_ja_kana_over_200m_ce"])

    def test_verify_release_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            rel = Path(tmp) / "release"
            (rel / "1b/inference").mkdir(parents=True)
            (rel / "1b/inference/manifest.json").write_text('{"ok": true}\n', encoding="utf-8")
            (rel / "README.md").write_text("# Synthetic\n", encoding="utf-8")
            (rel / ".gitattributes").write_text("*.pt filter=lfs\n", encoding="utf-8")
            (rel / "verify_release.py").write_text(hf_builder.VERIFY_RELEASE_PY, encoding="utf-8")

            files = {}
            for p in sorted(rel.rglob("*")):
                if p.is_file() and p.name not in {".gitattributes"}:
                    name = p.relative_to(rel).as_posix()
                    files[name] = {"bytes": p.stat().st_size, "sha256": _sha256(p)}
            release_doc = {
                "format": "vimeml_hf_release_v1",
                "repo_id": "Voltline/vimeml-multi-v1",
                "license": "gpl-3.0-or-later",
                "source_commit": "0000000",
                "files": files,
            }
            (rel / "RELEASE.json").write_text(json.dumps(release_doc, indent=1) + "\n", encoding="utf-8")
            sums = [
                f"{(files[n]['sha256'] if n in files else _sha256(rel / 'RELEASE.json'))}  {n}"
                for n in sorted(set(files) | {"RELEASE.json"})
            ]
            (rel / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")

            ok = subprocess.run([sys.executable, str(rel / "verify_release.py"), "--hashes"], check=False)
            self.assertEqual(ok.returncode, 0)

            (rel / "README.md").write_text("# Tampered\n", encoding="utf-8")
            bad = subprocess.run(
                [sys.executable, str(rel / "verify_release.py"), "--hashes"],
                capture_output=True,
                check=False,
            )
            self.assertNotEqual(bad.returncode, 0)

    def test_merge_zh_pinyin_test_shards_and_readme_render(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            frozen = work / "outputs/benchmarks/ime-pinyin-zh-v1/frozen-r2"
            frozen.mkdir(parents=True)
            records = [
                {
                    "id": "rec-0", "split": "test", "text": "今天去吃饭",
                    "full_input": "jintianquchifan", "words": ["今天", "去", "吃饭"], "abbreviations": [],
                },
                {
                    "id": "rec-1", "split": "test", "text": "明天见",
                    "full_input": "mingtianjian", "words": ["明天", "见"], "abbreviations": [],
                },
            ]
            (frozen / "test.jsonl").write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8"
            )
            ctx_path = work / "public-r2-test-contexts.jsonl"
            ctx_path.write_text(
                "\n".join(json.dumps({"id": r["id"], "infield": ""}) for r in records) + "\n", encoding="utf-8"
            )
            shard0 = work / "s0"
            shard1 = work / "s1"
            for d, rec in ((shard0, records[0]), (shard1, records[1])):
                d.mkdir()
                row = {
                    "id": rec["id"], "kind": "full", "input": rec["full_input"], "text": rec["text"],
                    "gen": [rec["text"]], "genScores": [-1.0], "prior": [-1.0], "calls": 1, "rows": 1,
                }
                (d / "rows.jsonl").write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
                (d / "summary.json").write_text(
                    json.dumps({"model": "1b", "checkpoint_sha256": "abc", "prior_failures": 0, "seconds": 1.0}),
                    encoding="utf-8",
                )
            merged_rows, merged_sum = mc._merge_zh_pinyin_shards(
                work,
                [shard0, shard1],
                "outputs/benchmarks/ime-pinyin-zh-v1/frozen-r2",
                work / "merged",
                contexts=ctx_path,
                confirmation={"path": "plan.md", "commit": "abc123"},
            )
            self.assertEqual([r["id"] for r in merged_rows], ["rec-0", "rec-1"])
            self.assertEqual(merged_sum["inputs"], 2)
            self.assertEqual(merged_sum["table"]["all"]["rescored_top1"], 100.0)

            pin = {"all": {"rescored_top1": 60.0}, "full": {"rescored_top1": 80.0}, "mixed": {"rescored_top1": 55.0}, "initials": {"rescored_top1": 30.0}}
            ja_t = {"notation_lenient_top1": {"rate": 90.0}, "exact_top1": {"rate": 75.0}}
            en_blk = {"next_word_top1": 23.0, "next_word_top3": 36.0, "prefix": {"p1": {"top1": 50.0}, "p2": {"top1": 66.0}, "p50": {"top1": 77.0}}, "ksr": 67.0}
            confirm_sum = {
                "table": {
                    "zh_public_r2": {"1b": pin, "200m-kd": pin, "zh-v2-20m": pin},
                    "zh_colloq_r2": {"1b": pin, "200m-kd": pin, "zh-v2-20m": pin},
                    "zh_standard_blind": {
                        "full": {"1b": {"all": {"top1": 1370, "top1_rate": 0.948}}, "200m-kd": {"all": {"top1": 1367, "top1_rate": 0.946}}},
                        "abbrev": {
                            "rime": {"all": {"top1": 147}},
                            "zh-v1": {"all": {"top1": 337}},
                            "1b": {"all": {"n": 964, "top1": 339, "top1_rate": 0.3516}},
                            "200m-kd": {"all": {"n": 964, "top1": 330, "top1_rate": 0.3423}},
                        },
                    },
                    "ja_kana": {"1b": ja_t, "200m-kd": ja_t},
                    "ja_colloq": {"1b": ja_t, "200m-kd": ja_t},
                    "ime_en_v1": {
                        "1b": {"overall": en_blk, "by_track": {"web": en_blk, "colloq": en_blk}},
                        "200m-kd": {"overall": en_blk, "by_track": {"web": en_blk, "colloq": en_blk}},
                    },
                },
                "tests_1b": {
                    "h1_zh_pinyin": {"diff": 5.0, "p": 1e-4},
                    "h1_ja_kana_vs_v42": {"net": 25, "p": 1e-3},
                    "h1_en_ksr": {"ksr_diff_points": 5.0, "net": 120, "p": 1e-4},
                },
            }
            m_meta = {"checkpoint_step": 318382, "parameter_count": 202670976}
            dev_info = {"missed_gate": "zh_colloq_not_below_zh_v2_20m", "candidate_top1": 40.51, "monolingual_zh_v2_20m_top1": 42.36, "diff_points": -1.85, "cluster_sign_flip_p": 0.014, "gates_passed": "11/12"}
            readme = hf_builder._build_readme(m_meta, m_meta, "multi-200m-32k-kd", confirm_sum, {}, {}, deviation_200m=dev_info)
            self.assertIn("90.00", readme)
            self.assertIn("75.00", readme)
            self.assertIn("blind abbrev (`964`)", readme)
            self.assertIn("Recorded release deviation", readme)


if __name__ == "__main__":
    unittest.main()
