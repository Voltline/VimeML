"""Build the staged Voltline/vimeml-multi-v1 Hugging Face release directory (`vimeml_hf_release_v1`).

Produces the standalone release tree matching `Voltline/vimeml-zh-v2` and `Voltline/vimeml-ja-v6`:
  1b/inference/{model.pt, tokenizer.model, manifest.json}
  1b/evaluation/summary.json
  200m/inference/{model.pt, tokenizer.model, manifest.json}
  200m/evaluation/summary.json
  readings/{vime_pinyin.dict.yaml, kana-index.json}
  source/               (clean `git archive HEAD` snapshot)
  .gitattributes, LICENSE, LICENSE-EXCEPTION, NOTICE.md, README.md
  infer.py, verify_release.py, RELEASE.json, SHA256SUMS.txt
"""
import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from vimeml.training.data import file_sha  # noqa: E402

REPO_ID = "Voltline/vimeml-multi-v1"
SOURCE_REPO = "https://github.com/Voltline/VimeML"
SOURCE_ENTRIES = (
    "LICENSE",
    "LICENSE-EXCEPTION",
    "NOTICE.md",
    "README.md",
    "configs",
    "pyproject.toml",
    "requirements",
    "requirements.txt",
    "scripts",
    "src",
)

GITATTRIBUTES_TEXT = """*.7z filter=lfs diff=lfs merge=lfs -text
*.arrow filter=lfs diff=lfs merge=lfs -text
*.bin filter=lfs diff=lfs merge=lfs -text
*.bz2 filter=lfs diff=lfs merge=lfs -text
*.ckpt filter=lfs diff=lfs merge=lfs -text
*.ftz filter=lfs diff=lfs merge=lfs -text
*.gz filter=lfs diff=lfs merge=lfs -text
*.h5 filter=lfs diff=lfs merge=lfs -text
*.joblib filter=lfs diff=lfs merge=lfs -text
*.lfs.* filter=lfs diff=lfs merge=lfs -text
*.mlmodel filter=lfs diff=lfs merge=lfs -text
*.model filter=lfs diff=lfs merge=lfs -text
*.msgpack filter=lfs diff=lfs merge=lfs -text
*.npy filter=lfs diff=lfs merge=lfs -text
*.npz filter=lfs diff=lfs merge=lfs -text
*.onnx filter=lfs diff=lfs merge=lfs -text
*.ot filter=lfs diff=lfs merge=lfs -text
*.parquet filter=lfs diff=lfs merge=lfs -text
*.pb filter=lfs diff=lfs merge=lfs -text
*.pickle filter=lfs diff=lfs merge=lfs -text
*.pkl filter=lfs diff=lfs merge=lfs -text
*.pt filter=lfs diff=lfs merge=lfs -text
*.pth filter=lfs diff=lfs merge=lfs -text
*.rar filter=lfs diff=lfs merge=lfs -text
*.safetensors filter=lfs diff=lfs merge=lfs -text
saved_model/**/* filter=lfs diff=lfs merge=lfs -text
*.tar.* filter=lfs diff=lfs merge=lfs -text
*.tar filter=lfs diff=lfs merge=lfs -text
*.tflite filter=lfs diff=lfs merge=lfs -text
*.tgz filter=lfs diff=lfs merge=lfs -text
*.wasm filter=lfs diff=lfs merge=lfs -text
*.xz filter=lfs diff=lfs merge=lfs -text
*.zip filter=lfs diff=lfs merge=lfs -text
*.zst filter=lfs diff=lfs merge=lfs -text
*tfevents* filter=lfs diff=lfs merge=lfs -text
readings/vime_pinyin.dict.yaml filter=lfs diff=lfs merge=lfs -text
"""

VERIFY_RELEASE_PY = '''"""Verify the release inventory; optionally check file SHA256 digests."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def safe_path(root, name):
    relative = PurePosixPath(name)
    if (not name or "\\\\" in name or relative.is_absolute()
            or any(part in {".", ".."} for part in name.split("/"))):
        raise ValueError(f"Invalid release path: {name}")
    result = root.joinpath(*relative.parts)
    if not result.resolve().is_relative_to(root.resolve()) or result.is_symlink():
        raise ValueError(f"Unsafe release path: {name}")
    return result


def verify(directory, hashes=False):
    root = Path(directory).resolve()
    manifest = json.loads((root / "RELEASE.json").read_text(encoding="utf-8"))
    if manifest.get("format") != "vimeml_hf_release_v1" or manifest.get("license") != "gpl-3.0-or-later":
        raise ValueError("Unsupported release format or license.")
    sums = {}
    for line in (root / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest) or name in sums:
            raise ValueError("Invalid checksum entry.")
        sums[name] = digest
    if set(sums) != set(manifest["files"]) | {"RELEASE.json"}:
        raise ValueError("Checksum inventory differs from RELEASE.json.")
    for name, digest in sums.items():
        path = safe_path(root, name)
        if not path.is_file():
            raise ValueError(f"Missing release file: {name}")
        if name != "RELEASE.json":
            entry = manifest["files"][name]
            if entry["bytes"] != path.stat().st_size or entry["sha256"] != digest:
                raise ValueError(f"Release inventory mismatch: {name}")
        if hashes and sha(path) != digest:
            raise ValueError(f"Release checksum mismatch: {name}")
    expected = set(sums) | {"SHA256SUMS.txt"}
    actual = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()
              and ".cache" not in p.relative_to(root).parts
              and "__pycache__" not in p.relative_to(root).parts
              and p.suffix != ".pyc" and p.relative_to(root).as_posix() != ".gitattributes"}
    if actual != expected:
        raise ValueError("Unexpected release file inventory.")
    return manifest, sorted(expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--hashes", action="store_true", help="Also read and hash every payload file.")
    args = parser.parse_args()
    manifest, files = verify(args.release, hashes=args.hashes)
    print(f"Verified {len(files)} files: {manifest['repo_id']} / source {manifest['source_commit']}")


if __name__ == "__main__":
    main()
'''

INFER_PY = '''"""FP32 trilingual inference for vimeml-multi-v1 (zh pinyin, ja kana, en completion, reranking).

  python infer.py --model 200m --keys woxiangchifan --context 今天中午
  python infer.py --model 200m --kana きょうはいいてんきですね
  python infer.py --model 200m --kana あした --context また --candidate 明日 --candidate あした
  python infer.py --model 1b --context "Please review this PR before " --en-prefix tom
  python infer.py --model 200m --context "Please finish the " --en-next
  python infer.py --model 200m --context 我们明天一起去 --candidate 吃饭 --candidate 迟饭
  python infer.py --model 200m --context 今天中午我们去 --zh-predict
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS = {"200m": "200m/inference", "1b": "1b/inference"}
BEAM, TOPK, LAMBDA = 16, 10, 1.6


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=sorted(MODELS), default="200m")
    parser.add_argument("--context", default="", help="Text left of the cursor.")
    parser.add_argument("--keys", help="Chinese pinyin keys (full, initials, or mixed).")
    parser.add_argument("--readings", type=Path, default=ROOT / "readings/vime_pinyin.dict.yaml",
                        help="Rime-format Chinese reading dictionary.")
    parser.add_argument("--kana", help="Japanese reading in hiragana or katakana.")
    parser.add_argument("--index", type=Path, default=ROOT / "readings/kana-index.json",
                        help="Hiragana reading -> vocabulary piece index.")
    parser.add_argument("--candidate", action="append", default=[],
                        help="Candidate string for JA merge or standalone LM reranking; repeat.")
    parser.add_argument("--en-next", action="store_true", help="Predict English next words after --context.")
    parser.add_argument("--en-prefix", help="Complete an English word prefix after --context.")
    parser.add_argument("--zh-predict", action="store_true", help="Predict Chinese phrases after --context.")
    parser.add_argument("--previous", action="append", default=[],
                        help="Earlier conversation turns for --zh-predict, oldest first.")
    parser.add_argument("--beam", type=int, default=BEAM)
    parser.add_argument("--topk", type=int, default=TOPK)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="cpu", help="cpu or cuda (GPU recommended for 1b and 200m).")
    args = parser.parse_args()

    if args.threads < 1:
        parser.error("threads must be positive.")
    modes = sum([
        bool(args.keys),
        bool(args.kana),
        bool(args.en_next or args.en_prefix is not None),
        bool(args.zh_predict),
    ])
    if modes > 1 or (modes == 0 and not args.candidate):
        parser.error("specify exactly one of --keys, --kana, --en-next/--en-prefix, --zh-predict, or --candidate.")

    sys.path.insert(0, str(ROOT / "source/src"))
    import torch
    from vimeml.benchmarks import kana_gen_ja, predict_zh
    from vimeml.deployment import zh_search
    from vimeml.deployment.ja_search import KanaIndex, to_hiragana
    from vimeml.deployment.multi_v1 import (
        BOS_ID,
        MULTI_SPECIAL_IDS,
        EnglishPieceDecoder,
        _log_softmax_np,
        configure_fp32,
        ja_task_scores,
        lm_score_candidates,
        lm_scores_safe,
        load_multi,
        multi_ja_search,
        multi_zh_search,
        zh_task_scores,
    )
    from vimeml.deployment.zh_torch_backend import ModelBatchBackend
    from vimeml.posttraining.zh_readings import ReadingTable

    torch.set_num_threads(args.threads)
    configure_fp32(args.device)
    path = ROOT / MODELS[args.model]
    model, sp, _ = load_multi(path / "model.pt", path / "tokenizer.model", args.device)

    with torch.inference_mode():
        if args.keys:
            index = zh_search.Index(sp, ReadingTable(str(args.readings)))
            ranked, _ = multi_zh_search(
                ModelBatchBackend(model, args.device), sp, index, args.keys, args.context,
                beam=args.beam, topk=args.topk, limit=int(model.config.context_length),
            )
            texts = [t for t, _, _ in ranked]
            gen = zh_task_scores(model, sp, args.keys, args.context, texts, device=args.device) if texts else []
            lm = lm_scores_safe(model, sp, args.context, texts, device=args.device) if texts else []
            rows = [
                {
                    "text": t,
                    "gen_score": g if g is not None else s,
                    "lm_score": l,
                    "final_score": None if l is None else (g if g is not None else s) + LAMBDA * l,
                }
                for (t, s, _), g, l in zip(ranked, gen, lm)
            ]
            rows.sort(key=lambda r: (r["final_score"] is None, -(r["final_score"] or 0.0)))
            result = {"model": args.model, "keys": args.keys, "context": args.context, "candidates": rows}
        elif args.kana:
            reading = to_hiragana(args.kana)
            ranked, stats = multi_ja_search(
                ModelBatchBackend(model, args.device), sp, KanaIndex.load(args.index), reading,
                args.context, beam=args.beam, topk=args.topk, limit=int(model.config.context_length),
            )
            generated = [t for t, _, _ in ranked]
            union = list(dict.fromkeys(args.candidate + generated))
            gen = ja_task_scores(model, sp, reading, args.context, union, device=args.device) if union else []
            lm = lm_scores_safe(model, sp, args.context, union, device=args.device) if union else []
            info = {t: (g, l) for t, g, l in zip(union, gen, lm)}
            shown = kana_gen_ja.merge_and_rank(args.candidate, generated, gen, lm, lam=LAMBDA) if union else []
            rows = [
                {
                    "text": t,
                    "generated": t in generated,
                    "gen_score": info[t][0],
                    "lm_score": info[t][1],
                    "final_score": None if None in info[t] else info[t][0] + LAMBDA * info[t][1],
                }
                for t in shown
            ]
            result = {
                "model": args.model,
                "kana": reading,
                "context": args.context,
                "search_fallback": stats.fallback,
                "candidates": rows,
            }
        elif args.en_next or args.en_prefix is not None:
            prefix = args.en_prefix or ""
            backend = ModelBatchBackend(model, args.device)
            decoder = EnglishPieceDecoder(sp)
            max_prefill = max(16, int(model.config.context_length) - 16)
            c_ids = sp.encode(args.context) if args.context else []
            if len(c_ids) > max_prefill - 1:
                c_ids = c_ids[-(max_prefill - 1):]
            rlp, rst = backend.prefill([BOS_ID] + c_ids)
            preds = decoder.search_from_root(
                backend, _log_softmax_np(rlp), rst, prefix=prefix, topk=args.topk, beam=args.beam
            )
            result = {"model": args.model, "context": args.context, "prefix": prefix, "predictions": preds}
        elif args.zh_predict:
            lm = predict_zh.VimeLM(model, sp, args.device, MULTI_SPECIAL_IDS)
            preds = predict_zh.predict(lm, args.previous, args.context, beam=args.beam, top=args.topk)
            result = {
                "model": args.model,
                "context": args.context,
                "previous_turns": args.previous,
                "predictions": [{"text": t, "log_probability_sum": s} for t, s in preds],
            }
        else:
            res = lm_score_candidates(model, sp, args.context, args.candidate, device=args.device)
            result = {
                "model": args.model,
                "context": args.context,
                "scores": res["scores"],
                "boundary_retokenized": res["boundary_retokenized"],
                "ranked_candidates": [
                    {"candidate": c, "log_probability_sum": s}
                    for s, c in sorted(zip(res["scores"], args.candidate), key=lambda x: -x[0])
                ],
            }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
'''

NOTICE_MD = """# Licensing and attribution

The `vimeml-multi-v1` weights, tokenizer, reading index, and the included VimeML source snapshot are licensed under the GNU General Public License version 3 or (at your option) any later version. `LICENSE-EXCEPTION` adds a permission for conveyance through application distribution services such as the App Store. The License text is in `LICENSE`.

## Training data attribution

Applications that bundle a model from this repository must show the model license and the following attribution. Each corpus has its own terms, independent of the model license. This repository contains no training text.

| Source | Terms | Link |
| --- | --- | --- |
| FineWeb2 `cmn_Hani` (Hugging Face; derived from Common Crawl), Chinese web partitions | ODC-By 1.0, also subject to the Common Crawl Terms of Use | https://huggingface.co/datasets/HuggingFaceFW/fineweb-2 |
| LCCC-base (thu-coai; Yida Wang, Pei Ke, Yinhe Zheng, Kaili Huang, Yong Jiang, Xiaoyan Zhu, Minlie Huang, *A Large-Scale Chinese Short-Text Conversation Dataset*, NLPCC 2020), included via the `export-r1` Chinese dialogue pool | MIT (repository license and dataset card). The repository README also states that the dataset and pretrained dialogue models are provided for research purposes. | https://github.com/thu-coai/CDial-GPT |
| FineWeb2 `jpn_Jpan` (Hugging Face; derived from Common Crawl), 44 of 175 train files (`ja-gen-export-v1` + non-overlapping `ja-gen-export-v2`), plus colloquial paragraphs selected by a classifier | ODC-By 1.0, also subject to the Common Crawl Terms of Use | https://huggingface.co/datasets/HuggingFaceFW/fineweb-2 |
| FineWeb `sample/100BT` (Hugging Face; derived from Common Crawl), 80 of 150 train files (`en-export-v1`), plus colloquial English paragraphs selected by a classifier | ODC-By 1.0, also subject to the Common Crawl Terms of Use | https://huggingface.co/datasets/HuggingFaceFW/fineweb |

All web and colloquial training sources passed rule cleaning, spam-host filtering, exact deduplication, and contamination screening against held-out development, test, and blind evaluation splits. Chinese training colloquial paragraphs come from `export-r1` (`cmn_Hani` chat paragraphs and LCCC-base) only.

### Reading resources

Pinyin and kana training pairs and constrained reading tables were generated using these dictionaries; `readings/` distributes the Chinese Rime reading table and the `32K` kana-to-token index (`readings/kana-index.json`), without distributing UniDic or SudachiDict packages.

| Resource | Terms | Link |
| --- | --- | --- |
| rime-ice (`8105` / `41448` / `vime_pinyin.dict.yaml`) | GPL-3.0 | https://github.com/iDvel/rime-ice |
| unidic-lite (UniDic 2.1.2, via fugashi) | Package MIT; UniDic data under BSD 3-Clause, GPL or LGPL | https://github.com/polm/unidic-lite |
| SudachiDict core (Works Applications) | Apache-2.0 | https://github.com/WorksApplications/SudachiDict |

## Evaluation-only sources

CrossWOZ (Apache-2.0), RiSAWOZ (MIT), KdConv (Apache-2.0), and CPED (Apache-2.0 repository license) supply the Chinese Standard (`ime-standard-zh-v1-r1`), public pinyin (`ime-pinyin-zh-v1-r2`), and prediction (`ime-predict-zh-v1-r1`) benchmarks. Held-out FineWeb2 `cmn_Hani`, Douban, MMChat, and Tieba turns supply `ime-pinyin-zh-colloq-v1-r2`. WRIME ver2 (CC BY-NC-ND 4.0) and JMultiWOZ (CC BY-SA 4.0) supply `ime-kana-ja-v1` and Japanese Standard; held-out FineWeb2 `jpn_Jpan` supplies `ime-kana-ja-colloq-v1`; candidate pools come from AzooKey and librime (`rime-ice`). Held-out FineWeb `sample/100BT` supplies `ime-en-v1`. None of these evaluation splits enter the weights; this repository distributes aggregate metrics only.

## Third-party software

SentencePiece, PyTorch, and other runtime dependencies are installed separately under their own licenses. `source/` is the unmodified snapshot of the recorded `VimeML` source commit.
"""


def _git(repo, *args):
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _verify_bundle(bundle_dir, expected_ckpt_sha):
    manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("format") != "vimeml_inference_bundle_multi_desktop_v1" or manifest.get("status") != "complete":
        raise SystemExit(f"Invalid bundle manifest in {bundle_dir}")
    if manifest.get("checkpoint_sha256") != expected_ckpt_sha:
        raise SystemExit(f"Bundle checkpoint_sha256 mismatch in {bundle_dir}")
    if manifest.get("logits_check", {}).get("max_abs_diff") != 0.0:
        raise SystemExit(f"Bundle logits_check != 0.0 in {bundle_dir}")
    for fname, entry in manifest["files"].items():
        p = bundle_dir / fname
        if not p.is_file() or p.stat().st_size != entry["bytes"] or file_sha(p) != entry["sha256"]:
            raise SystemExit(f"Bundle file checksum mismatch: {p}")
    return manifest


def _load_arm_dev(dev_evals_dir, zh_extras_dir, arm_name):
    arm_dev = dev_evals_dir / arm_name
    zh_ex = zh_extras_dir / arm_name
    out = {}
    if (arm_dev / "val_bpc/summary.json").is_file():
        bpc = json.loads((arm_dev / "val_bpc/summary.json").read_text(encoding="utf-8"))
        out["validation_loss"] = bpc.get("validation_loss")
        out["bpc"] = bpc.get("bpc")
    if (arm_dev / "zh_standard/summary.json").is_file():
        zstd = json.loads((arm_dev / "zh_standard/summary.json").read_text(encoding="utf-8"))["tracks"]
        out["zh_standard_dev"] = {
            t: {"all": zstd[t]["all"], "fallbacks": zstd[t]["fallbacks"]} for t in ("full", "abbrev")
        }
    if (arm_dev / "zh_pinyin/summary.json").is_file():
        zp = json.loads((arm_dev / "zh_pinyin/summary.json").read_text(encoding="utf-8"))
        out["zh_pinyin_r1_dev"] = {
            "inputs": zp["inputs"],
            "prior_failures": zp["prior_failures"],
            "tables": {k: zp["tables_by_lambda"][k] for k in ("0.00", "1.60") if k in zp["tables_by_lambda"]},
        }
    for key, sub in (("zh_colloq_r1_dev", "zh_colloq_r1"), ("zh_colloq_r2_dev", "zh_colloq_r2"), ("zh_public_r2_dev", "zh_public_r2")):
        p = zh_ex / sub / "summary.json"
        if p.is_file():
            d = json.loads(p.read_text(encoding="utf-8"))
            out[key] = {
                "inputs": d["inputs"],
                "prior_failures": d["prior_failures"],
                "tables": {k: d["tables_by_lambda"][k] for k in ("0.00", "1.60") if k in d["tables_by_lambda"]},
            }
    if (zh_ex / "zh_predict/score.json").is_file():
        pr = json.loads((zh_ex / "zh_predict/score.json").read_text(encoding="utf-8"))
        out["zh_predict_dev"] = {
            "track_a": pr["track_a"],
            "track_b": pr["track_b"]["chosen"],
            "track_c": pr["track_c"],
            "track_d": pr["track_d"],
        }
    if (arm_dev / "ja_kana/summary.json").is_file():
        jk = json.loads((arm_dev / "ja_kana/summary.json").read_text(encoding="utf-8"))
        out["ja_kana_dev"] = {k: jk[k] for k in ("read_default", "lm_only", "generation_only", "azookey_baseline") if k in jk}
    if (arm_dev / "ja_colloq/summary.json").is_file():
        jc = json.loads((arm_dev / "ja_colloq/summary.json").read_text(encoding="utf-8"))
        out["ja_colloq_dev"] = {k: jc[k] for k in ("read_default", "lm_only", "generation_only", "azookey_baseline") if k in jc}
    if (arm_dev / "ja_standard/summary.json").is_file():
        js = json.loads((arm_dev / "ja_standard/summary.json").read_text(encoding="utf-8"))
        out["ja_standard_dev"] = {
            "items": js["items"],
            "lm_only": {
                "exact_top1": js["lm_only"]["exact_top1"],
                "exact_top3": js["lm_only"]["exact_top3"],
                "notation_lenient_top1": js["lm_only"]["notation_lenient_top1"],
            },
            "azookey_baseline": {
                "exact_top1": js["azookey_baseline"]["exact_top1"],
                "notation_lenient_top1": js["azookey_baseline"]["notation_lenient_top1"],
            },
        }
    if (arm_dev / "en_dev/summary.json").is_file():
        en = json.loads((arm_dev / "en_dev/summary.json").read_text(encoding="utf-8"))
        out["ime_en_dev"] = en["metrics"]
    return out


def _fmt_pct(value):
    return f"{float(value):.2f}%"


def _build_eval_summary(key, arm, release_name, training_desc, bundle_manifest, confirm_sum, dev_metrics):
    arm_key = "1b" if key == "1b" else ("200m-kd" if arm == "multi-200m-32k-kd" else "200m-ce")
    tbl = confirm_sum["table"]
    if key == "1b":
        paired_section = confirm_sum["tests_1b"]
    elif arm_key == "200m-kd":
        paired_section = {**confirm_sum["tests_200m_kd"], "vs_200m_ce": confirm_sum["kd_vs_ce"]}
    else:
        paired_section = confirm_sum["tests_200m_ce"]

    return {
        "format": "vimeml_public_evaluation_multi_v1",
        "model": release_name,
        "arm": arm,
        "checkpoint_sha256": bundle_manifest["checkpoint_sha256"],
        "checkpoint_step": bundle_manifest["checkpoint_step"],
        "parameter_count": bundle_manifest["parameter_count"],
        "bundle_manifest_sha256": bundle_manifest["_manifest_sha256"],
        "training": training_desc,
        "decoding": {
            "tokenizer_vocab": 32768,
            "tokenizer_sha256": confirm_sum["tokenizer_sha256"],
            "zh_readings_sha256": confirm_sum["zh_readings_sha256"],
            "ja_kana_index_sha256": confirm_sum["kana_index_sha256"],
            "zh_ja_beam": confirm_sum["settings"]["beam"],
            "zh_ja_topk": confirm_sum["settings"]["topk"],
            "rescoring_lambda": confirm_sum["settings"]["lambda"],
            "en_beam": confirm_sum["settings"]["beam"],
        },
        "decision": confirm_sum["decision"],
        "confirmed_test_and_blind": {
            "ime_pinyin_zh_v1_r2_test": tbl["zh_public_r2"][arm_key],
            "ime_pinyin_zh_colloq_v1_r2_test": tbl["zh_colloq_r2"][arm_key],
            "ime_standard_zh_v1_r1_blind_full": tbl["zh_standard_blind"]["full"][arm_key],
            "ime_standard_zh_v1_r1_blind_abbrev": tbl["zh_standard_blind"]["abbrev"][arm_key],
            "ime_kana_ja_v1_test": tbl["ja_kana"][arm_key],
            "ime_kana_ja_colloq_v1_test": tbl["ja_colloq"][arm_key],
            "ime_en_v1_test": tbl["ime_en_v1"][arm_key],
            "paired_tests": paired_section,
        },
        "development_benchmarks": dev_metrics,
        "desktop_latency": "not measured in this release",
    }


def _build_readme(m200, m1b, arm_200m, confirm_sum, dev_200, dev_1b, deviation_200m=None):
    arm200_key = "200m-kd" if arm_200m == "multi-200m-32k-kd" else "200m-ce"
    tbl = confirm_sum["table"]
    zp200 = tbl["zh_public_r2"][arm200_key]
    zp1b = tbl["zh_public_r2"]["1b"]
    zp_rs = tbl["zh_public_r2"]["zh-v2-20m"]
    zc200 = tbl["zh_colloq_r2"][arm200_key]
    zc1b = tbl["zh_colloq_r2"]["1b"]
    zc_rs = tbl["zh_colloq_r2"]["zh-v2-20m"]
    st_f = tbl["zh_standard_blind"]["full"]
    st_a = tbl["zh_standard_blind"]["abbrev"]
    jk = tbl["ja_kana"]
    jc = tbl["ja_colloq"]
    en200 = tbl["ime_en_v1"][arm200_key]["overall"]
    en1b = tbl["ime_en_v1"]["1b"]["overall"]
    en_w200 = tbl["ime_en_v1"][arm200_key]["by_track"]["web"]
    en_w1b = tbl["ime_en_v1"]["1b"]["by_track"]["web"]
    en_c200 = tbl["ime_en_v1"][arm200_key]["by_track"]["colloq"]
    en_c1b = tbl["ime_en_v1"]["1b"]["by_track"]["colloq"]

    step_200 = (
        "`multi-200m-32k-kd` (318,382 CE updates + 40,000 online KD updates from `1b`)"
        if arm_200m == "multi-200m-32k-kd"
        else "`multi-200m-32k` (318,382 CE updates)"
    )

    pr200_a = dev_200.get("zh_predict_dev", {}).get("track_a", {})
    pr1b_a = dev_1b.get("zh_predict_dev", {}).get("track_a", {})
    pr200_b = dev_200.get("zh_predict_dev", {}).get("track_b", {})
    pr1b_b = dev_1b.get("zh_predict_dev", {}).get("track_b", {})
    deviation_line = ""
    if deviation_200m is not None:
        deviation_line = (
            f'\n- **Recorded release deviation (`v1-200m`)**: `{arm_200m}` passed '
            f'`{deviation_200m["gates_passed"]}` confirmation gates (all JA/EN external gates, ZH public `r2`, '
            f'ZH Standard `blind`, and all `5/5` KD-vs-CE consistency guards), scoring '
            f'`{deviation_200m["candidate_top1"]:.2f}%` vs `{deviation_200m["monolingual_zh_v2_20m_top1"]:.2f}%` '
            f'(`{deviation_200m["diff_points"]:+.2f}` pts, `p={deviation_200m["cluster_sign_flip_p"]:.3g}`) against '
            f'monolingual dialogue-post-trained `vimeml-zh-v2-20m` on `ime-pinyin-zh-colloq-v1-r2` test; '
            f'released jointly as a recorded cross-family deviation.'
        )

    t1b = confirm_sum["tests_1b"]
    return f"""---
language:
- zh
- ja
- en
license: gpl-3.0
pipeline_tag: text-generation
tags:
- pytorch
- multilingual
- chinese
- japanese
- english
- pinyin
- kana-kanji-conversion
- input-method
- causal-lm
- contextual-reranking
- gqa
- rope
---

# VimeML Trilingual v1 (`vimeml-multi-v1`)

`vimeml-multi-v1` is a trilingual decoder-only transformer family for Simplified Chinese, Japanese, and English input methods. Each model handles Chinese pinyin-to-sentence generation, Chinese candidate reranking and phrase prediction, Japanese kana-to-text generation and AzooKey candidate reranking/merging, English causal next-word/prefix completion, and natural Chinese-English / Japanese-English code-switched contexts in one shared backbone and `32,768`-piece Unigram vocabulary.

This repository holds the two released desktop PyTorch models in `200m/` and `1b/`. A third research run (`multi-1b-48k`) is not released here. Both desktop checkpoints run in PyTorch (FP32 exported bundles); there are no Core ML packages and desktop inference latency is not measured in this release.

| Directory | Model | Arm / Step | Parameters | Targets |
| --- | --- | --- | ---: | --- |
| `200m/` | `vimeml-multi-v1-200m` | `{arm_200m}` / step `{m200["checkpoint_step"]:,}` | {m200["parameter_count"]:,} | Desktop GPU (PyTorch FP32) |
| `1b/` | `vimeml-multi-v1-1b` | `multi-1b-32k` / step `{m1b["checkpoint_step"]:,}` | {m1b["parameter_count"]:,} | Desktop GPU (PyTorch FP32) |

This is a custom `Arch2Decoder` PyTorch implementation (`source/`), not a Transformers `AutoModel` or chat assistant model. There is no `trust_remote_code`.

## Files

| Path | Contents |
| --- | --- |
| `200m/inference/` | FP32 inference weights (`model.pt`, no optimizer state), shared `tokenizer.model` (`32,768` pieces), and `manifest.json` (zero-diff logits check) |
| `200m/evaluation/summary.json` | Aggregate confirmed test/blind and offline development metrics for `vimeml-multi-v1-200m`; no benchmark text |
| `1b/inference/` | FP32 inference weights (`model.pt`, no optimizer state), shared `tokenizer.model`, and `manifest.json` |
| `1b/evaluation/summary.json` | Aggregate confirmed test/blind and offline development metrics for `vimeml-multi-v1-1b`; no benchmark text |
| `readings/vime_pinyin.dict.yaml` | Chinese pinyin reading table (Rime format, SHA256 `3a1654cd…0c8a`) |
| `readings/kana-index.json` | Hiragana reading -> `32,768`-vocab piece index (SHA256 `9724d8aa…389d`) |
| `source/` | Unmodified `VimeML` source snapshot at the commit recorded in `RELEASE.json` |
| `infer.py` | FP32 trilingual inference CLI (`--keys`, `--kana`, `--en-next`, `--en-prefix`, `--zh-predict`, `--candidate`) |
| `verify_release.py` | Verifies the inventory (`--hashes` checks every SHA256) |
| `RELEASE.json`, `SHA256SUMS.txt` | Complete file manifest with byte sizes and SHA256 digests |
| `LICENSE`, `LICENSE-EXCEPTION`, `NOTICE.md` | GPL-3.0-or-later, App Store exception, and corpus/dictionary attribution |

## How it works

1. **Unified special tokens (`0..15`)**: `0 <pad>`, `1 <unk>`, `2 <bos>`, `3 <eos>`, `4 <CTX>`, `5 <ZH_PY>`, `6 <JA_KANA>`, `7 <OUT>`, `8..14` reserved, `15 "\\n"`, preserving `256` byte fallback pieces and all `181` single-kana pieces.
2. **Language-model mode**: `[BOS] + text`, with no language prefix token, used for English completion, Chinese phrase prediction, and cross-lingual candidate reranking (`lm_score`).
3. **Pinyin / kana task mode**: `[BOS, <CTX>] + left_context + [<ZH_PY> | <JA_KANA>] + reading + [<OUT>]`. Constrained beam search (`beam = 16`, top `10`) decodes outputs matching `readings/`; Chinese outputs and Japanese AzooKey union candidates are rescored with `gen_score + 1.6 * lm_score`.

## Architecture & Training

Both models share Pre-norm RMSNorm (`1e-5`), SwiGLU, no bias, tied embeddings, RoPE (`theta = 10000`), `4:1` grouped-query attention (`head_dim = 64`), per-head QK-RMSNorm, `context_length = 512`, and `pack_length = 2048` block-causal packing across an 8-store trilingual mixture (`163.35B` packed training tokens at `32,768` vocab):

- **Chinese**: FineWeb2 `cmn_Hani` + `LCCC-base` (`zh_web` 40.99B, `zh_colloq` 0.91B effective at 6x, `zh_pinyin` 15.62B).
- **Japanese**: FineWeb2 `jpn_Jpan` (`44/175` shards; `ja_web` 40.00B, `ja_colloq` 1.47B effective at 3.38x, `ja_kana` 17.30B).
- **English**: FineWeb `sample/100BT` (`80/150` shards; `en_web` 50.87B, `en_colloq` 0.60B effective at 6x).
- **Schedules**: `vimeml-multi-v1-1b` (`d=2048, L=22, Q=32, KV=8, d_ff=5504`) trained one pass (`318,382` updates). `vimeml-multi-v1-200m` (`d=1024, L=15, Q=16, KV=4, d_ff=2816`) uses {step_200}.

## Confirmed Test & Blind Results

Opened once under a preregistered confirmation plan across six held-out `test` / `blind` splits (`beam = 16`, `topk = 10`, `lambda = 1.6`, 20,000-permutation cluster sign-flip tests, two-sided `alpha = 0.05`):

### Chinese (`ime-pinyin-zh-v1-r2` test, `ime-pinyin-zh-colloq-v1-r2` test, `ime-standard-zh-v1-r1` blind)

| Benchmark | Metric | Baseline | **`v1-200m`** | **`v1-1b`** |
| --- | --- | --- | ---: | ---: |
| `ime-pinyin-zh-v1-r2` test (`3,372`) | Self-rescored Top-1 (all / full / mixed / initials) | `v2-20m` `54.4` | **{zp200["all"]["rescored_top1"]:.1f}** ({zp200["full"]["rescored_top1"]:.1f} / {zp200["mixed"]["rescored_top1"]:.1f} / {zp200["initials"]["rescored_top1"]:.1f}) | **{zp1b["all"]["rescored_top1"]:.1f}** ({zp1b["full"]["rescored_top1"]:.1f} / {zp1b["mixed"]["rescored_top1"]:.1f} / {zp1b["initials"]["rescored_top1"]:.1f}) |
| `ime-pinyin-zh-colloq-v1-r2` test (`4,710`) | Self-rescored Top-1 (all / full / mixed / initials) | `v2-20m` `42.4` | **{zc200["all"]["rescored_top1"]:.1f}** ({zc200["full"]["rescored_top1"]:.1f} / {zc200["mixed"]["rescored_top1"]:.1f} / {zc200["initials"]["rescored_top1"]:.1f}) | **{zc1b["all"]["rescored_top1"]:.1f}** ({zc1b["full"]["rescored_top1"]:.1f} / {zc1b["mixed"]["rescored_top1"]:.1f} / {zc1b["initials"]["rescored_top1"]:.1f}) |
| `ime-standard-zh-v1-r1` blind full (`1,445`) | Exact Top-1 hits / rate | Rime `1,045` (`72.3%`), `zh-v1` `1,355` (`93.8%`) | **{st_f[arm200_key]["all"]["top1"]}** ({100*st_f[arm200_key]["all"]["top1_rate"]:.2f}%) | **{st_f["1b"]["all"]["top1"]}** ({100*st_f["1b"]["all"]["top1_rate"]:.2f}%) |
| `ime-standard-zh-v1-r1` blind abbrev (`{st_a["1b"]["all"]["n"]}`) | Exact Top-1 hits / rate | Rime `{st_a["rime"]["all"]["top1"]}`, `zh-v1` `{st_a["zh-v1"]["all"]["top1"]}` | **{st_a[arm200_key]["all"]["top1"]}** ({100*st_a[arm200_key]["all"]["top1_rate"]:.2f}%) | **{st_a["1b"]["all"]["top1"]}** ({100*st_a["1b"]["all"]["top1_rate"]:.2f}%) |

### Japanese (`ime-kana-ja-v1` test `600` & `ime-kana-ja-colloq-v1` test `600`, AzooKey 20 + generated 10)

| Benchmark | Metric | V4.2 rerank | `ja-v6-20m` (`c40`) | `ja-v6-200m` | **`v1-200m`** | **`v1-1b`** |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `ime-kana-ja-v1` test | Lenient / Exact Top-1 | `85.00` / `67.00` | `88.00` / `71.67` | `89.33` / `73.00` | **{jk[arm200_key]["notation_lenient_top1"]["rate"]:.2f}** / **{jk[arm200_key]["exact_top1"]["rate"]:.2f}** | **{jk["1b"]["notation_lenient_top1"]["rate"]:.2f}** / **{jk["1b"]["exact_top1"]["rate"]:.2f}** |
| `ime-kana-ja-colloq-v1` test | Lenient / Exact Top-1 | `84.83` / `63.50` | `89.50` / `74.00` | `90.00` / `75.33` | **{jc[arm200_key]["notation_lenient_top1"]["rate"]:.2f}** / **{jc[arm200_key]["exact_top1"]["rate"]:.2f}** | **{jc["1b"]["notation_lenient_top1"]["rate"]:.2f}** / **{jc["1b"]["exact_top1"]["rate"]:.2f}** |

### English (`ime-en-v1` test, `400` items: `200` web + `200` colloquial)

| Track | Model | Next-word T1 / T3 | Prefix `p1` / `p2` / `p50` T1 | KSR |
| --- | --- | ---: | ---: | ---: |
| Overall (`400`) | `v1-200m` / **`v1-1b`** | `{en200["next_word_top1"]:.2f} / {en200["next_word_top3"]:.2f}` vs **`{en1b["next_word_top1"]:.2f} / {en1b["next_word_top3"]:.2f}`** | `{en200["prefix"]["p1"]["top1"]:.2f} / {en200["prefix"]["p2"]["top1"]:.2f} / {en200["prefix"]["p50"]["top1"]:.2f}` vs **`{en1b["prefix"]["p1"]["top1"]:.2f} / {en1b["prefix"]["p2"]["top1"]:.2f} / {en1b["prefix"]["p50"]["top1"]:.2f}`** | `{en200["ksr"]:.2f}%` vs **`{en1b["ksr"]:.2f}%`** |
| Web (`200`) / Colloq (`200`) | **`v1-1b`** | `{en_w1b["next_word_top1"]:.2f}%` / `{en_c1b["next_word_top1"]:.2f}%` | `p2` `{en_w1b["prefix"]["p2"]["top1"]:.2f}%` / `{en_c1b["prefix"]["p2"]["top1"]:.2f}%` | `{en_w1b["ksr"]:.2f}%` / `{en_c1b["ksr"]:.2f}%` |
| Web (`200`) / Colloq (`200`) | `v1-200m` | `{en_w200["next_word_top1"]:.2f}%` / `{en_c200["next_word_top1"]:.2f}%` | `p2` `{en_w200["prefix"]["p2"]["top1"]:.2f}%` / `{en_c200["prefix"]["p2"]["top1"]:.2f}%` | `{en_w200["ksr"]:.2f}%` / `{en_c200["ksr"]:.2f}%` |

- **Paired primary checks (`v1-1b`)**: vs `200m-ce` ZH `public-r2` `+{t1b["h1_zh_pinyin"]["diff"]:.2f}` pts (`p={t1b["h1_zh_pinyin"]["p"]:.3g}`), vs `V4.2` JA `kana` `+{t1b["h1_ja_kana_vs_v42"]["net"]}` items (`p={t1b["h1_ja_kana_vs_v42"]["p"]:.3g}`), vs `200m-ce` EN KSR `+{t1b["h1_en_ksr"]["ksr_diff_points"]:.2f}` pts (`+{t1b["h1_en_ksr"]["net"]}` saved chars, `p={t1b["h1_en_ksr"]["p"]:.3g}`).
- **Chinese prediction (`ime-predict-zh-v1` development, Track A Top-3 / Track B savings)**: `v1-200m` `{100*(pr200_a.get("top3", {}).get("micro") or 0):.2f}%` / `{100*(pr200_b.get("savings") or 0):.2f}%`, `v1-1b` `{100*(pr1b_a.get("top3", {}).get("micro") or 0):.2f}%` / `{100*(pr1b_b.get("savings") or 0):.2f}%`. Full breakdown in `1b/evaluation/summary.json` and `200m/evaluation/summary.json`.{deviation_line}

## Use

```bash
pip install -r source/requirements.txt
python verify_release.py --hashes
python infer.py --model 200m --device cuda --keys woxiangchifan --context 今天中午
python infer.py --model 200m --device cuda --kana きょうはいいてんきですね
python infer.py --model 1b --device cuda --context "Please review this PR before " --en-prefix tom
python infer.py --model 200m --device cuda --context 我们明天一起去 --candidate 吃饭 --candidate 迟饭
python infer.py --model 200m --device cuda --context 今天中午我们去 --zh-predict
```

## Limitations

- Target models are desktop GPU PyTorch checkpoints (`~0.8 GB` for `200m`, `~4.2 GB` for `1b` in FP32); there are no Core ML packages and desktop latency was not measured in this release.
- Pinyin and kana generation search can only produce pieces reachable via `readings/`; code-switching anchors are natural ASCII spans (`<= 16` chars).
- The models rank text without safety alignment tuning; downstream products should apply output filtering.

## License

GPL-3.0-or-later, with `LICENSE-EXCEPTION` for application store distribution. Downstream distributions must retain `LICENSE`, `LICENSE-EXCEPTION`, and `NOTICE.md`.
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=ROOT)
    parser.add_argument("--bundle-1b", type=Path, required=True)
    parser.add_argument("--bundle-200m", type=Path, required=True)
    parser.add_argument("--confirm-summary", type=Path, required=True)
    parser.add_argument("--zh-extras-dir", type=Path, required=True)
    parser.add_argument("--dev-evals-dir", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--ship-200m-deviation", choices=["multi-200m-32k-kd", "multi-200m-32k"])
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args()

    repo_root = args.repo_root.resolve()
    out_dir = args.out_dir.resolve()
    if out_dir.exists():
        raise SystemExit(f"Release output already exists: {out_dir}")
    dev_evals_dir = (args.dev_evals_dir or (repo_root / "outputs/multi-v1/evals-v32768")).resolve()

    if not args.allow_dirty:
        dirty = _git(repo_root, "status", "--porcelain", "--untracked-files=no")
        if dirty:
            raise SystemExit(f"Repository has uncommitted tracked changes:\n{dirty}")
    source_commit = _git(repo_root, "rev-parse", "--short", "HEAD")

    confirm_sum = json.loads(args.confirm_summary.resolve().read_text(encoding="utf-8"))
    dec = confirm_sum["decision"]
    if not dec.get("passed_1b"):
        raise SystemExit(f"Confirmation did not pass for 1b: {dec}")

    arm_1b = dec["ships_1b"]
    deviation_200m = None
    if dec.get("passed_200m"):
        arm_200m = dec["ships_200m"]
    elif args.ship_200m_deviation:
        arm_200m = args.ship_200m_deviation
        dkey = "200m_kd" if arm_200m == "multi-200m-32k-kd" else "200m_ce"
        gate_dict = dec[dkey]
        other_failed = [
            k for k, v in gate_dict.items()
            if k not in {"passed", "h2_kd_zh_public_gain", "zh_colloq_not_below_zh_v2_20m"} and v is not True
        ]
        if other_failed:
            raise SystemExit(f"Unexpected failed gates for {arm_200m}: {other_failed}")
        paired_col = confirm_sum["tests_200m_kd" if arm_200m == "multi-200m-32k-kd" else "tests_200m_ce"]["zh_colloq_vs_rs"]
        deviation_200m = {
            "missed_gate": "zh_colloq_not_below_zh_v2_20m",
            "benchmark": "ime-pinyin-zh-colloq-v1-r2 test (4,710 inputs)",
            "candidate_top1": round(float(paired_col["candidate_top1"]), 2),
            "monolingual_zh_v2_20m_top1": round(float(paired_col["baseline_top1"]), 2),
            "diff_points": round(float(paired_col["diff"]), 2),
            "cluster_sign_flip_p": float(paired_col["cluster_sign_flip_p"]),
            "gates_passed": "11/12" if arm_200m == "multi-200m-32k-kd" else "6/7",
            "rationale": (
                "Cross-family gate against Chinese-only dialogue-post-trained vimeml-zh-v2-20m on "
                "Douban/MMChat/Tieba-containing colloquial r2 test; multi-200m passed all other ZH public, "
                "ZH Standard, JA kana/colloquial, EN KSR, and KD consistency gates."
            ),
        }
    else:
        raise SystemExit(f"Confirmation did not pass for both releases: {dec}")
    ckpt_1b_sha = confirm_sum["candidates"]["1b"]["sha256"]
    ckpt_200m_sha = confirm_sum["candidates"]["200m-kd" if arm_200m == "multi-200m-32k-kd" else "200m-ce"]["sha256"]

    m1b = _verify_bundle(args.bundle_1b.resolve(), ckpt_1b_sha)
    m200 = _verify_bundle(args.bundle_200m.resolve(), ckpt_200m_sha)
    m1b["_manifest_sha256"] = file_sha(args.bundle_1b.resolve() / "manifest.json")
    m200["_manifest_sha256"] = file_sha(args.bundle_200m.resolve() / "manifest.json")
    if m1b["files"]["tokenizer.model"]["sha256"] != m200["files"]["tokenizer.model"]["sha256"]:
        raise SystemExit("1b and 200m bundles must share identical tokenizer.model")

    out_dir.mkdir(parents=True, exist_ok=False)

    # 1. Inference bundles
    for slot, src_dir in (("1b", args.bundle_1b.resolve()), ("200m", args.bundle_200m.resolve())):
        dst = out_dir / slot / "inference"
        dst.mkdir(parents=True, exist_ok=True)
        for name in ("model.pt", "tokenizer.model", "manifest.json"):
            shutil.copyfile(src_dir / name, dst / name)

    # 2. Shared readings
    readings_dir = out_dir / "readings"
    readings_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(repo_root / "outputs/zh-readings/dict/vime_pinyin.dict.yaml", readings_dir / "vime_pinyin.dict.yaml")
    shutil.copyfile(repo_root / "outputs/multi-v1/kana-index-v32768.json", readings_dir / "kana-index.json")

    # 3. Clean source snapshot from git archive HEAD
    archive_bytes = subprocess.check_output(
        ["git", "-C", str(repo_root), "archive", "--format=tar", "HEAD", *SOURCE_ENTRIES],
    )
    src_out = out_dir / "source"
    src_out.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(archive_bytes), mode="r:") as tf:
        for member in tf.getmembers():
            if member.issym() or member.islnk() or Path(member.name).is_absolute() or ".." in Path(member.name).parts:
                raise SystemExit(f"Unsafe archive entry in source snapshot: {member.name}")
            if member.isdir():
                (src_out / member.name).mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                target = src_out / member.name
                target.parent.mkdir(parents=True, exist_ok=True)
                with tf.extractfile(member) as src_f, target.open("wb") as dst_f:
                    shutil.copyfileobj(src_f, dst_f)

    # 4. Evaluation summaries
    dev_1b = _load_arm_dev(dev_evals_dir, args.zh_extras_dir.resolve(), arm_1b)
    dev_200 = _load_arm_dev(dev_evals_dir, args.zh_extras_dir.resolve(), arm_200m)
    (out_dir / "1b/evaluation").mkdir(parents=True, exist_ok=True)
    (out_dir / "200m/evaluation").mkdir(parents=True, exist_ok=True)
    eval_1b = _build_eval_summary(
        "1b",
        arm_1b,
        "vimeml-multi-v1-1b",
        "One-pass trilingual joint pretraining from random weights (318,382 updates, 163.35B packed tokens, 32,768 vocab)",
        m1b,
        confirm_sum,
        dev_1b,
    )
    eval_200 = _build_eval_summary(
        "200m",
        arm_200m,
        "vimeml-multi-v1-200m",
        (
            "318,382-step trilingual joint pretraining + 40,000-step online distillation from multi-1b-32k"
            if arm_200m == "multi-200m-32k-kd"
            else "One-pass trilingual joint pretraining from random weights (318,382 updates, 163.35B packed tokens, 32,768 vocab)"
        ),
        m200,
        confirm_sum,
        dev_200,
    )
    if deviation_200m is not None:
        eval_200["release_deviation"] = deviation_200m
    (out_dir / "1b/evaluation/summary.json").write_text(
        json.dumps(eval_1b, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    (out_dir / "200m/evaluation/summary.json").write_text(
        json.dumps(eval_200, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n"
    )

    # 5. Root metadata, scripts, legal & model card
    shutil.copyfile(repo_root / "LICENSE", out_dir / "LICENSE")
    shutil.copyfile(repo_root / "LICENSE-EXCEPTION", out_dir / "LICENSE-EXCEPTION")
    (out_dir / ".gitattributes").write_text(GITATTRIBUTES_TEXT, encoding="utf-8", newline="\n")
    (out_dir / "verify_release.py").write_text(VERIFY_RELEASE_PY, encoding="utf-8", newline="\n")
    (out_dir / "infer.py").write_text(INFER_PY, encoding="utf-8", newline="\n")
    (out_dir / "NOTICE.md").write_text(NOTICE_MD, encoding="utf-8", newline="\n")
    (out_dir / "README.md").write_text(
        _build_readme(m200, m1b, arm_200m, confirm_sum, dev_200, dev_1b, deviation_200m=deviation_200m),
        encoding="utf-8",
        newline="\n",
    )

    # 6. Build RELEASE.json + SHA256SUMS.txt
    excluded = {".gitattributes", "RELEASE.json", "SHA256SUMS.txt"}
    files_meta = {}
    for p in sorted(out_dir.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(out_dir).as_posix()
        if rel in excluded:
            continue
        files_meta[rel] = {"bytes": p.stat().st_size, "sha256": file_sha(p)}

    model_200_doc = {
        "release_name": "vimeml-multi-v1-200m",
        "arm": arm_200m,
        "architecture": m200["architecture"],
        "checkpoint_sha256": ckpt_200m_sha,
        "bundle_manifest_sha256": m200["_manifest_sha256"],
    }
    if deviation_200m is not None:
        model_200_doc["release_deviation"] = deviation_200m

    release_doc = {
        "format": "vimeml_hf_release_v1",
        "repo_id": REPO_ID,
        "license": "gpl-3.0-or-later",
        "model_version": "multi-v1",
        "architecture": "arch2_decoder",
        "models": {
            "200m": model_200_doc,
            "1b": {
                "release_name": "vimeml-multi-v1-1b",
                "arm": arm_1b,
                "architecture": m1b["architecture"],
                "checkpoint_sha256": ckpt_1b_sha,
                "bundle_manifest_sha256": m1b["_manifest_sha256"],
            },
        },
        "tokenizer_sha256": m1b["files"]["tokenizer.model"]["sha256"],
        "kana_index_sha256": file_sha(readings_dir / "kana-index.json"),
        "zh_readings_sha256": file_sha(readings_dir / "vime_pinyin.dict.yaml"),
        "source_repository": SOURCE_REPO,
        "source_commit": source_commit,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "files": files_meta,
    }
    release_path = out_dir / "RELEASE.json"
    release_path.write_text(
        json.dumps(release_doc, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    sums_lines = []
    for name in sorted(set(files_meta) | {"RELEASE.json"}):
        digest = files_meta[name]["sha256"] if name in files_meta else file_sha(release_path)
        sums_lines.append(f"{digest}  {name}")
    (out_dir / "SHA256SUMS.txt").write_text("\n".join(sums_lines) + "\n", encoding="utf-8", newline="\n")

    print(
        json.dumps(
            {
                "repo_id": REPO_ID,
                "source_commit": source_commit,
                "files": len(files_meta) + 2,
                "arm_200m": arm_200m,
                "arm_1b": arm_1b,
                "out_dir": str(out_dir),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
