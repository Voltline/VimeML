"""Build, attach Core ML to, verify, and optionally upload `Voltline/vimeml-zh-v3` (`20m/`).

Mobile-only release repository for `vimeml-zh-v3-20m` (`w6_m9_d384_s2`, 9L `d=384` pure fused MQA,
`RoPE + QK-norm`, 0 `ShortConv`, `17,776,896` params). Desktop `200m/` and `800m/` stay in
`Voltline/vimeml-zh-v2`.

Two supported workflows:
1. Initial build (cluster, PyTorch + evaluation + readings + clean `source/` snapshot):
   HF_TOKEN=... python -X utf8 scripts/zh/deployment/build_hf_release_zh_v3_20m.py \
     --allow-pending-coreml \
     --default-policy v3_cons_s7 --allow-cons-s7-pass \
     --confirm-summary outputs/benchmarks/zh-v3-20m-confirmation/run-01/summary.json \
     --descriptive-json outputs/benchmarks/zh-v3-20m-confirmation/run-01/descriptive.json \
     --preflight-json outputs/benchmarks/zh-v3-20m-confirmation/run-01/preflight.json \
     --out-dir artifacts/releases/hf-vimeml-zh-v3 \
     --upload

2. Attach Mac-built Core ML `INT8 block-32` `.mlpackage` folders to an existing snapshot:
   HF_TOKEN=... python -X utf8 scripts/zh/deployment/build_hf_release_zh_v3_20m.py \
     --attach-coreml \
     --stateless-coreml <path-to-stateless-int8-b32> \
     --kvbatch5-coreml <path-to-kvbatch-v5-int8-merged> \
     --out-dir artifacts/releases/hf-vimeml-zh-v3-with-coreml \
     --upload
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parents[3]
REPO_ID = "Voltline/vimeml-zh-v3"
V2_REPO_URL = "https://huggingface.co/Voltline/vimeml-zh-v2"
SOURCE_REPO = "https://github.com/Voltline/VimeML"
MODEL_VERSION = "zh-v3"
RELEASE_NAME = "vimeml-zh-v3-20m"
DEFAULT_ARM = "w6_m9_d384_s2"
EXPECTED_CKPT_SHA256 = "52b44967d918e736a5ec9f5fbcce4b7de55d5c1c5f9bcc5af95f20636ea71e30"
EXPECTED_BUNDLE_MANIFEST_SHA256 = "828efcab4ba0495760995b80488cabb5ec498f9012c4296533f75d7207a82ed2"
EXPECTED_TOKENIZER_SHA256 = "68bd37c45bcb018b32b2eef5b241561ab5b6dc1b77c1c3aadcc1b41c4bf47e5a"
EXPECTED_READINGS_SHA256 = "3a1654cd5ce20ecacd88046186c34ad87e748a494f7078f23c1ad15492eb0c8a"
EXPECTED_SUMMARY_SHA256 = "ae35792452a04fb9297f4121dd8bd9ca7ba079229835fe20a085c788d5c62323"
EXPECTED_DESCRIPTIVE_SHA256 = "84f0954d0d29f1e519c537ba2b4787b5cd32be5c407f35c7e9ab929a3bc20803"
EXPECTED_PREFLIGHT_SHA256 = "2c092b3f80ce968c8fe0d397c2275ccceeb403ec8460f3eb3eb0ce51af80c751"
CONT_ID = 37
POLICY_CHOICES = ("v3_s7_b12_g4", "v3_cons_s7", "v3_s6_b12_g4", "v3_cons_s6")
DEFAULT_POLICY_CHOICES = ("v3_s7_b12_g4", "v3_cons_s7")

G4_DECISION_KEYS = (
    "h1_s7_b12_g4_flips_reduced_vs_rs_p05",
    "g2_online_g4_top1_no_drop_vs_rs_p05",
    "g2_online_g4_top1_margin_vs_inc",
)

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
COREML_REQUIRED_FILES = (
    "Manifest.json",
    "Data/com.apple.CoreML/model.mlmodel",
    "Data/com.apple.CoreML/weights/weight.bin",
)
STATELESS_FORMAT = "vimeml_coreml_zh_v3_stateless_v1"
KVBATCH5_FORMAT = "vimeml_coreml_zh_v3_kv_batch_v5_merged"
KVBATCH5_FUNCTIONS = {"logits", "scored", "score", "prefix"}

GITATTRIBUTES_TEXT = (
    "*.7z filter=lfs diff=lfs merge=lfs -text\n"
    "*.arrow filter=lfs diff=lfs merge=lfs -text\n"
    "*.bin filter=lfs diff=lfs merge=lfs -text\n"
    "*.bz2 filter=lfs diff=lfs merge=lfs -text\n"
    "*.ckpt filter=lfs diff=lfs merge=lfs -text\n"
    "*.ftz filter=lfs diff=lfs merge=lfs -text\n"
    "*.gz filter=lfs diff=lfs merge=lfs -text\n"
    "*.h5 filter=lfs diff=lfs merge=lfs -text\n"
    "*.joblib filter=lfs diff=lfs merge=lfs -text\n"
    "*.lfs.* filter=lfs diff=lfs merge=lfs -text\n"
    "*.mlmodel filter=lfs diff=lfs merge=lfs -text\n"
    "*.model filter=lfs diff=lfs merge=lfs -text\n"
    "*.msgpack filter=lfs diff=lfs merge=lfs -text\n"
    "*.npy filter=lfs diff=lfs merge=lfs -text\n"
    "*.npz filter=lfs diff=lfs merge=lfs -text\n"
    "*.onnx filter=lfs diff=lfs merge=lfs -text\n"
    "*.ot filter=lfs diff=lfs merge=lfs -text\n"
    "*.parquet filter=lfs diff=lfs merge=lfs -text\n"
    "*.pb filter=lfs diff=lfs merge=lfs -text\n"
    "*.pickle filter=lfs diff=lfs merge=lfs -text\n"
    "*.pkl filter=lfs diff=lfs merge=lfs -text\n"
    "*.pt filter=lfs diff=lfs merge=lfs -text\n"
    "*.pth filter=lfs diff=lfs merge=lfs -text\n"
    "*.rar filter=lfs diff=lfs merge=lfs -text\n"
    "*.safetensors filter=lfs diff=lfs merge=lfs -text\n"
    "saved_model/**/* filter=lfs diff=lfs merge=lfs -text\n"
    "*.tar.* filter=lfs diff=lfs merge=lfs -text\n"
    "*.tar filter=lfs diff=lfs merge=lfs -text\n"
    "*.tflite filter=lfs diff=lfs merge=lfs -text\n"
    "*.tgz filter=lfs diff=lfs merge=lfs -text\n"
    "*.wasm filter=lfs diff=lfs merge=lfs -text\n"
    "*.xz filter=lfs diff=lfs merge=lfs -text\n"
    "*.zip filter=lfs diff=lfs merge=lfs -text\n"
    "*.zst filter=lfs diff=lfs merge=lfs -text\n"
    "*tfevents* filter=lfs diff=lfs merge=lfs -text\n"
    "readings/vime_pinyin.dict.yaml filter=lfs diff=lfs merge=lfs -text\n"
)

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
    actual = {
        p.relative_to(root).as_posix()
        for p in root.rglob("*")
        if p.is_file()
        and ".cache" not in p.relative_to(root).parts
        and "__pycache__" not in p.relative_to(root).parts
        and p.suffix != ".pyc"
        and p.relative_to(root).as_posix() != ".gitattributes"
    }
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

INFER_PY_TEMPLATE = '''"""FP32 pinyin-to-sentence generation, incremental consensus sliding, reranking and prediction.

  python infer.py --keys woxiangchifan --context 今天中午
  python infer.py --keys woxiangchifan --context 今天中午 --incremental --policy __DEFAULT_POLICY__
  python infer.py --context 我们明天一起去 --candidate 吃饭 --candidate 迟饭
  python infer.py --context 我们明天一起去
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "20m/inference"
BEAM, TOPK, LAMBDA = 16, 10, 1.6
DEFAULT_POLICY = "__DEFAULT_POLICY__"
POLICY_CHOICES = ["v3_s7_b12_g4", "v3_cons_s7", "v3_s6_b12_g4", "v3_cons_s6"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--context", default="", help="Text left of the cursor (the client keeps the last 64 characters).")
    parser.add_argument("--keys", help="Raw pinyin keys: full pinyin, initials, or a mix, without separators.")
    parser.add_argument("--incremental", action="store_true",
                        help="Run streaming keystroke-by-keystroke consensus sliding decoding.")
    parser.add_argument("--policy", default=DEFAULT_POLICY, choices=POLICY_CHOICES,
                        help="Incremental decoding policy for --incremental.")
    parser.add_argument("--readings", type=Path, default=ROOT / "readings/vime_pinyin.dict.yaml",
                        help="Rime-format .dict.yaml with per-character readings (default: the included dictionary).")
    parser.add_argument("--candidate", action="append", help="Candidate string; repeat to rerank.")
    parser.add_argument("--previous", action="append", default=[],
                        help="Earlier turn of the conversation, oldest first (prediction only).")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="cpu", help="cpu or cuda.")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("threads must be positive.")
    if args.incremental and not args.keys:
        parser.error("--incremental requires --keys.")
    sys.path.insert(0, str(ROOT / "source/src"))
    import torch
    from vimeml.benchmarks import pinyin_gen_zh, predict_zh
    from vimeml.benchmarks.zh13_lm_scores import score_item
    from vimeml.deployment import zh_inc_search, zh_search
    from vimeml.deployment.zh_torch_backend import ModelBatchBackend
    from vimeml.deployment.zh_v3_coreml import BundleLMZhV3
    from vimeml.posttraining.zh_readings import ReadingTable

    class SingleBosNLVimeLM(predict_zh.VimeLM):
        """Join previous turns with newline under a single BOS, matching v3 prediction usage."""

        def context(self, turns, prefix):
            bos = self.special["bos"]
            limit = self.context_length - predict_zh.RESERVE
            tail = self.processor.encode(prefix) if prefix else []
            prefix_tokens = tail[-(limit - 1):] if tail else []
            sep = self.processor.encode("\\n")
            turn_tokens = []
            for turn in reversed(turns):
                if not turn:
                    continue
                piece = [*self.processor.encode(turn), *sep]
                if 1 + len(turn_tokens) + len(prefix_tokens) + len(piece) > limit:
                    break
                turn_tokens = piece + turn_tokens
            return [bos, *turn_tokens, *prefix_tokens]

    torch.set_num_threads(args.threads)
    device = args.device
    bundle = BundleLMZhV3(MODEL_DIR)
    model, sp, special = bundle.model.float().eval().to(device), bundle.processor, bundle.special
    if args.keys and args.incremental:
        table = ReadingTable(str(args.readings))
        index = zh_search.Index(sp, table)
        char_map, _, valid_syls, valid_inits = zh_inc_search.build_char_spellings_map(table)
        pol = zh_inc_search.named_policy(args.policy)
        cont_id = zh_inc_search.resolve_cont_id(sp) if pol.end_mode == "cont_or_eos" else None
        dec = zh_inc_search.TrajectoryDecoder(
            ModelBatchBackend(model, device), sp, index, pol, args.context,
            char_map, valid_syls, valid_inits, cont_id=cont_id,
        )
        steps = []
        for t in range(1, len(args.keys) + 1):
            pred, stats = dec.step(args.keys[:t])
            steps.append({
                "keys": args.keys[:t],
                "prediction": pred,
                "committed_chars": stats["committed_chars"],
                "rescore_called": stats.get("rescore_called", 1),
            })
        result = {"keys": args.keys, "context": args.context, "policy": args.policy, "cont_id": cont_id, "steps": steps}
    elif args.keys:
        index = zh_search.Index(sp, ReadingTable(str(args.readings)))
        ranked, _ = zh_search.search(ModelBatchBackend(model, device), sp, index, args.keys, args.context,
                                     "task", BEAM, TOPK)
        texts = [t for t, _, _ in ranked]
        lm = pinyin_gen_zh.prior_scores(model, sp, args.context, texts, device) if texts else []
        rows = [{"text": t, "gen_score": s, "lm_score": lm[i], "final_score": s + LAMBDA * lm[i]}
                for i, (t, s, _) in enumerate(ranked)]
        rows.sort(key=lambda r: -r["final_score"])
        result = {"keys": args.keys, "context": args.context, "candidates": rows}
    elif args.candidate:
        result = score_item(model, sp, args.context, args.candidate, device)
        result["ranked_candidates"] = [
            {"candidate": c, "log_probability_sum": s}
            for s, c in sorted(zip(result["scores"], args.candidate), key=lambda x: -x[0])
        ]
    else:
        lm = SingleBosNLVimeLM(model, sp, device, special)
        predictions = predict_zh.predict(lm, args.previous, args.context)
        result = {"context": args.context, "previous_turns": args.previous,
                  "predictions": [{"text": t, "log_probability_sum": s} for t, s in predictions]}
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
'''

NOTICE_MD = """# Licensing and attribution

The vimeml-zh-v3 weights, tokenizer, Core ML packages (when attached), and the included VimeML code are licensed under the GNU General Public License version 3 or (at your option) any later version. `LICENSE-EXCEPTION` adds a permission for conveyance through application distribution services such as the App Store. The License text is in `LICENSE`.

## Training data attribution

Applications that bundle a model from this repository must show the model license and the following attribution. Each corpus has its own terms, independent of the model license. This repository contains no training text.

### Pretraining and pinyin training (also through distillation from the 200M teacher)

| Source | Terms | Link |
| --- | --- | --- |
| FineWeb2 `cmn_Hani` (Hugging Face; derived from Common Crawl) | ODC-By 1.0, also subject to the Common Crawl Terms of Use | https://huggingface.co/datasets/HuggingFaceFW/fineweb-2 |
| LCCC-base (thu-coai; Yida Wang, Pei Ke, Yinhe Zheng, Kaili Huang, Yong Jiang, Xiaoyan Zhu, Minlie Huang, *A Large-Scale Chinese Short-Text Conversation Dataset*, NLPCC 2020) | MIT (repository license and dataset card). The repository README also states that the dataset and pretrained dialogue models are provided for research purposes. | https://github.com/thu-coai/CDial-GPT |

### Colloquial post-training (`20m`)

| Source | Terms as published by the source | Link |
| --- | --- | --- |
| Douban Conversation Corpus (Yu Wu, Wei Wu, Chen Xing, Ming Zhou, Zhoujun Li, *Sequential Matching Network: A New Architecture for Multi-turn Response Selection in Retrieval-based Chatbots*, ACL 2017) | No license stated; the authors ask users to cite the paper | https://github.com/MarkWuNLP/MultiTurnResponseSelection |
| MMChat (Yinhe Zheng, Guanyi Chen, Xin Liu, Jian Sun, *MMChat: Multi-Modal Chat Dataset on Social Media*, LREC 2022), the authors' LCCC-filtered dialogues | Collected from Weibo; the dataset card asks users to follow Weibo's policy and to restrict use of the dataset to non-commercial purposes | https://github.com/silverriver/MMChat |
| Baidu Tieba Sun Xiaochuan Comments Dataset (Ziyu Zheng and zyw, 2025) | Dataset card body: CC BY-NC 4.0 (its metadata header says CC BY 4.0) | https://huggingface.co/datasets/Orphanage/Baidu_Tieba_SunXiaochuan |

The colloquial paragraphs from FineWeb2 and the dialogue turns above passed rule cleaning and an LLM quality screen before training. The later new-word reuse step (`rs-p05`) and incremental stability step (`inc-kl`) train on the same text and add no source. The models contain no copy of these datasets, and this repository distributes none of their text.

## Evaluation-only sources

CrossWOZ (Apache-2.0), RiSAWOZ (MIT), KdConv (Apache-2.0), and CPED (Apache-2.0 repository license) were used for evaluation only. They do not enter the weights; this repository distributes aggregate metrics, not their text.

## Third-party software

SentencePiece and other runtime dependencies are installed separately and keep their upstream licenses. `source/` is the unchanged snapshot of the recorded source commit.
"""

COREML_METRICS = {
    "format": "vimeml_coreml_zh_v3_kv_batch_v5_merged",
    "compute_units": "CPU_ONLY",
    "compute_precision": "fp32",
    "kv_precision": "fp32",
    "weights_recipe": "int8-b32",
    "conv_layers": 0,
    "has_qkv_conv": False,
    "mac_check_st_max_abs": 3.24e-5,
    "mac_check_kv_max_abs": 7.44e-5,
    "mac_fixture_step_max_abs": 2.19e-5,
    "mac_fixture_score_max_abs": 2.09e-5,
    "mac_fixture_order": "8/8",
    "swift_unit_test_score_max_err": 1.92e-5,
    "swift_backspace_exact": "20/20",
    "mac_search_125": {"rescored_top1": 124, "gen_top1": 122, "cases": 125},
    "mac_incremental_agreement_pct": {
        "overall": 97.23,
        "cons_s6": 96.86,
        "cons_s7": 97.15,
        "s7_b12_g4": 97.05,
        "s6_b12_g4": 97.84,
        "backspace": "20/20",
    },
    "mac_p48_p50_ms": {
        "prompt_prefix": 2.77,
        "extend_1": 1.05,
        "scored_b16": 3.28,
        "scored_b12": 3.00,
        "scored_b10": 2.72,
        "score_b16": 15.55,
        "score_b4": 5.67,
        "loadorder_after_peak_mib": [1.9, 15.4],
    },
    "iphone_13_pro": {
        "v2_cons_s7": {
            "f150_top1": "120/240 (50.00%)",
            "freeze_drop": -1,
            "gt150_gt100_pct": [0.4, 15.0],
            "e2e_p50_p90_p95_ms": [70.6, 107.9, 119.0],
            "rime_le60_pct": 99.4,
            "rescore_skipped_pct": 0.0,
            "long_13plus_p50_p95_ms": [62.5, 102.6],
            "backspace": "20/20",
            "thermal_3x65s_p50_ms": [73.6, 75.5, 74.8],
            "steady_phys_footprint_peak_mib": 51.25,
            "delta_peak_mib": 40.81,
            "load_ms": 621,
        },
        "v3_cons_s7": {
            "f150_top1": "121/240 (50.42%)",
            "freeze_drop": 0,
            "vs_v2": "+8/-7 (p=1.000)",
            "gt150_gt100_pct": [0.3, 13.1],
            "e2e_p50_p90_p95_ms": [69.1, 105.1, 116.2],
            "rime_le60_pct": 99.6,
            "rescore_skipped_pct": 0.0,
        },
        "v3_s7_b12_g4": {
            "f150_top1": "122/240 (50.83%)",
            "freeze_drop": 0,
            "vs_v2": "+9/-7 (p=0.804)",
            "gt150_gt100_pct": [0.1, 9.0],
            "e2e_p50_p90_p95_ms": [63.6, 98.2, 109.0],
            "rime_le60_pct": 99.6,
            "rescore_skipped_pct": 13.5,
            "long_13plus_p50_p95_ms": [60.3, 95.9],
            "backspace": "20/20",
            "thermal_3x65s_p50_ms": [65.3, 64.8, 65.0],
            "steady_phys_footprint_peak_mib": 30.17,
            "delta_peak_mib": 19.83,
            "load_ms": 865,
        },
    },
}


def _file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _strip_cluster_ids(obj):
    if isinstance(obj, dict):
        return {k: _strip_cluster_ids(v) for k, v in obj.items() if not k.endswith("_cluster_ids")}
    if isinstance(obj, list):
        return [_strip_cluster_ids(x) for x in obj]
    return obj


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _verify_inference_bundle(bundle_dir: Path, allow_custom_hashes: bool = False) -> tuple[dict, str]:
    manifest_path = bundle_dir / "manifest.json"
    if not manifest_path.is_file():
        raise SystemExit(f"Missing inference manifest: {manifest_path}")
    manifest_sha = _file_sha(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "complete" or manifest.get("architecture") != "tiny_gpt_zh_v3":
        raise SystemExit(f"Inference bundle not complete or wrong architecture: {bundle_dir}")
    if not allow_custom_hashes:
        if EXPECTED_BUNDLE_MANIFEST_SHA256 != "EXPECTED_BUNDLE_MANIFEST_SHA256_PLACEHOLDER":
            if manifest_sha != EXPECTED_BUNDLE_MANIFEST_SHA256:
                raise SystemExit(
                    f"Inference manifest SHA256 mismatch: {manifest_sha} != {EXPECTED_BUNDLE_MANIFEST_SHA256}"
                )
        if manifest.get("checkpoint_sha256") != EXPECTED_CKPT_SHA256:
            raise SystemExit(
                f"checkpoint_sha256 mismatch: {manifest.get('checkpoint_sha256')} != {EXPECTED_CKPT_SHA256}"
            )
        if manifest.get("tokenizer_identity", {}).get("tokenizer_model_sha256") != EXPECTED_TOKENIZER_SHA256:
            raise SystemExit("tokenizer_model_sha256 mismatch in inference manifest")
    for fname, entry in manifest.get("files", {}).items():
        p = bundle_dir / fname
        if not p.is_file() or p.stat().st_size != entry["bytes"] or _file_sha(p) != entry["sha256"]:
            raise SystemExit(f"Inference file checksum mismatch: {p}")
    return manifest, manifest_sha


def _verify_coreml_dir(
    pkg_dir: Path,
    expected_bundle_sha: str,
    expected_ckpt_sha: str,
    expected_tok_sha: str,
    is_kvbatch5: bool,
) -> tuple[dict, str]:
    manifest_path = pkg_dir / "manifest.json"
    if not manifest_path.is_file():
        raise SystemExit(f"Missing Core ML manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("recipe") != "int8-b32":
        raise SystemExit(f"Unexpected Core ML recipe in {pkg_dir}: {manifest.get('recipe')}")
    expected_fmt = KVBATCH5_FORMAT if is_kvbatch5 else STATELESS_FORMAT
    if manifest.get("format") and manifest.get("format") != expected_fmt:
        raise SystemExit(f"Unexpected Core ML format in {pkg_dir}: {manifest.get('format')} != {expected_fmt}")
    bundle_meta = manifest.get("bundle", {})
    if bundle_meta.get("bundle_manifest_sha256") != expected_bundle_sha:
        raise SystemExit(
            f"Core ML bundle_manifest_sha256 mismatch in {pkg_dir}: "
            f"{bundle_meta.get('bundle_manifest_sha256')} != {expected_bundle_sha}"
        )
    if bundle_meta.get("checkpoint_sha256") != expected_ckpt_sha:
        raise SystemExit(
            f"Core ML checkpoint_sha256 mismatch in {pkg_dir}: "
            f"{bundle_meta.get('checkpoint_sha256')} != {expected_ckpt_sha}"
        )
    if bundle_meta.get("tokenizer_sha256") != expected_tok_sha:
        raise SystemExit(
            f"Core ML tokenizer_sha256 mismatch in {pkg_dir}: "
            f"{bundle_meta.get('tokenizer_sha256')} != {expected_tok_sha}"
        )
    if is_kvbatch5 and set(manifest.get("functions", {})) != KVBATCH5_FUNCTIONS:
        raise SystemExit(
            f"Unexpected kvbatch-v5 functions in {pkg_dir}: {sorted(manifest.get('functions', {}))}"
        )
    mlpkg = pkg_dir / "model.mlpackage"
    for rel in COREML_REQUIRED_FILES:
        f = mlpkg / rel
        if not f.is_file() or f.stat().st_size <= 0:
            raise SystemExit(f"Missing or empty Core ML payload file: {f}")
    return manifest, _file_sha(manifest_path)


def _copy_coreml(src_dir: Path, dst_dir: Path) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src_dir / "manifest.json", dst_dir / "manifest.json")
    for rel in COREML_REQUIRED_FILES:
        target = dst_dir / "model.mlpackage" / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src_dir / "model.mlpackage" / rel, target)


def _extract_source_snapshot(repo_root: Path, src_out: Path) -> None:
    archive_bytes = subprocess.check_output(
        ["git", "-C", str(repo_root), "archive", "--format=tar", "HEAD", *SOURCE_ENTRIES],
    )
    src_out.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(archive_bytes), mode="r:") as tf:
        for member in tf.getmembers():
            if (
                member.issym()
                or member.islnk()
                or Path(member.name).is_absolute()
                or ".." in Path(member.name).parts
            ):
                raise SystemExit(f"Unsafe archive entry in source snapshot: {member.name}")
            if member.isdir():
                (src_out / member.name).mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                target = src_out / member.name
                target.parent.mkdir(parents=True, exist_ok=True)
                with tf.extractfile(member) as src_f, target.open("wb") as dst_f:
                    shutil.copyfileobj(src_f, dst_f)


def _run_verify_release(out_dir: Path) -> dict:
    spec = importlib.util.spec_from_file_location("verify_release", out_dir / "verify_release.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    manifest, files = mod.verify(out_dir, hashes=True)
    return {"verified_files": len(files), "source_commit": manifest["source_commit"]}


def _validate_policy_gate(
    decision: dict,
    default_policy: str,
    allow_cons_s7_pass: bool,
    ship_g4_deviation: bool,
    require_gate: bool,
) -> dict:
    non_g4_checks = {k: bool(v) for k, v in decision.items() if k != "passed" and k not in G4_DECISION_KEYS}
    g4_checks = {k: bool(v) for k, v in decision.items() if k in G4_DECISION_KEYS}
    all_passed = bool(decision.get("passed"))
    cons_s7_all_passed = bool(non_g4_checks) and all(non_g4_checks.values())
    status_meta = {
        "default_incremental_policy": default_policy,
        "preregistered_all_passed": all_passed,
        "non_g4_checks_passed": cons_s7_all_passed,
        "passed_count": sum(1 for k, v in decision.items() if k != "passed" and v),
        "total_checks": sum(1 for k in decision if k != "passed"),
        "failed_checks": [k for k, v in decision.items() if k != "passed" and not v],
        "deviation": None,
    }
    if all_passed:
        return status_meta
    if default_policy == "v3_cons_s7" and allow_cons_s7_pass:
        if not cons_s7_all_passed:
            raise SystemExit(
                f"Cannot use --allow-cons-s7-pass: non-g4 checks failed: "
                f"{[k for k, v in non_g4_checks.items() if not v]}"
            )
        status_meta["deviation"] = {
            "mode": "cons_s7_default_policy",
            "note": (
                "Released with v3_cons_s7 (beam=16) as the default policy; all non-g4 preregistered "
                "checks passed. Optional gated policy v3_s7_b12_g4 failed g2_online_g4_top1_margin_vs_inc "
                "(-1.5287 pt vs -1.50 pt margin)."
            ),
        }
        return status_meta
    if ship_g4_deviation:
        status_meta["deviation"] = {
            "mode": "recorded_g4_margin_deviation",
            "note": (
                "Released with recorded deviation on g2_online_g4_top1_margin_vs_inc "
                "(v3_s7_b12_g4 vs inc-kl-r2 cons_s7: -1.5287 pt vs -1.50 pt non-inferiority margin; "
                "all other 12/13 checks passed including 10/10 non-g4 checks)."
            ),
        }
        return status_meta
    if require_gate:
        raise SystemExit(
            f"Confirmation decision.passed is False (failed: {status_meta['failed_checks']}). "
            "Pass --default-policy v3_cons_s7 --allow-cons-s7-pass OR --ship-g4-deviation explicitly."
        )
    return status_meta


def _build_eval_doc(
    confirm_summary: Path,
    descriptive_json: Path | None,
    preflight_json: Path | None,
    gate_meta: dict,
    coreml_status: str,
) -> dict:
    s = json.loads(confirm_summary.read_text(encoding="utf-8"))
    summary_sha = _file_sha(confirm_summary)
    desc_sha = _file_sha(descriptive_json) if descriptive_json is not None else None
    pre_sha = _file_sha(preflight_json) if preflight_json is not None else None
    desc = json.loads(descriptive_json.read_text(encoding="utf-8")) if descriptive_json is not None else None
    preflight = json.loads(preflight_json.read_text(encoding="utf-8")) if preflight_json is not None else None

    return {
        "format": "vimeml_public_evaluation_zh_v3",
        "model": RELEASE_NAME,
        "arm": DEFAULT_ARM,
        "checkpoint_sha256": EXPECTED_CKPT_SHA256,
        "released_utc_date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "desktop_models_repo": V2_REPO_URL,
        "default_incremental_policy": gate_meta["default_incremental_policy"],
        "cont_id": CONT_ID,
        "coreml_status": coreml_status,
        "lineage": [
            "zh13-12k-fresh-s2-c128 Stage 1 (844,730 updates)",
            "200M teacher KD (90,000 updates)",
            "colloq-c40 (30,000 updates, 200M teacher)",
            "rs-p05 (10,000 updates, new-word reuse)",
            "inc-kl (4,000 updates, CONT_ID=37 incremental stability)",
        ],
        "r2_test_and_blind_confirmation": {
            "use": (
                "third opening of r2 test splits (first rs-p05 2026-12-08, second inc-kl-r2 2026-12-22) "
                "plus ime-standard-zh-v1-r1 blind; sentence-clustered sign-flip (20,000 permutations, "
                "two-sided, alpha 0.05) and exact two-sided McNemar"
            ),
            "decision": s["decision"],
            "release_gate_record": gate_meta,
            "summary_sha256": summary_sha,
            "descriptive_sha256": desc_sha,
            "preflight_sha256": pre_sha,
            "settings": s.get("settings"),
            "preflight": _strip_cluster_ids(preflight),
            "h1": _strip_cluster_ids(s["h1"]),
            "guards": _strip_cluster_ids(s["guards"]),
            "table": _strip_cluster_ids(s["table"]),
            "descriptive": _strip_cluster_ids(desc),
        },
        "coreml": COREML_METRICS,
        "benchmark_labels": (
            "pinyin sets: three automatic readers agree on every character, not hand-reviewed; "
            "new-word test version: slot words replaced with held-out names and words; Standard: AI-reviewed"
        ),
    }


def _render_readme(
    default_policy: str,
    coreml_status: str,
    eval_doc: dict,
    gate_meta: dict,
    bundle_manifest_sha: str,
) -> str:
    conf = eval_doc["r2_test_and_blind_confirmation"]
    h1_s7 = conf["h1"]["cons_s7_vs_rs_p05"]
    h1_g4 = conf["h1"]["s7_b12_g4_vs_rs_p05"]
    g = conf["guards"]
    g1t = g["g1_online_s7_top1_vs_inc"]
    g1f = g["g1_online_s7_flips_vs_inc"]
    g2r = g["g2_online_g4_top1_vs_rs_p05"]
    g2i = g["g2_online_g4_top1_vs_inc"]
    g3 = g["g3_colloq_r2_full_vs_inc"]
    g4 = g["g4_public_r2_full_vs_inc"]
    g5i = g["g5_newword_b_vs_inc"]
    g5c = g["g5_newword_b_vs_c40"]
    g6 = g["g6_newword_o_vs_inc"]
    g7v = g["g7_standard_blind_full_vs_v1"]
    g7i = g["g7_standard_blind_full_vs_inc"]
    dec = conf["decision"]

    def _pf(flag: bool) -> str:
        return "Pass" if flag else "Fail"

    if coreml_status == "attached":
        coreml_line = (
            "`20m/coreml/ios18-int8-block32-kvbatch-v5/` and `20m/coreml/ios18-int8-block32/` "
            "are included in this snapshot (Mac-built, iOS 18, CPU_ONLY FP32 compute, INT8 block-32 weights)."
        )
    else:
        coreml_line = (
            "Core ML `.mlpackage` folders (`ios18-int8-block32` and `ios18-int8-block32-kvbatch-v5`) "
            "are pending macOS attachment via `scripts/zh/deployment/build_hf_release_zh_v3_20m.py --attach-coreml`."
        )

    deviation_note = ""
    if gate_meta.get("deviation"):
        deviation_note = f"\n> **Release gate record ({gate_meta['passed_count']}/{gate_meta['total_checks']} checks passed):** {gate_meta['deviation']['note']}\n"

    return f"""---
language:
- zh
license: gpl-3.0
pipeline_tag: text-generation
tags:
- pytorch
- coreml
- chinese
- pinyin
- input-method
- causal-lm
- mqa
- rope
- pinyin-to-sentence
- contextual-reranking
- incremental-decoding
- tiny-gpt
---

# VimeML Chinese v3 (`vimeml-zh-v3-20m`)

VimeML Chinese v3 ships the third-generation mobile Simplified Chinese decoder-only model (`vimeml-zh-v3-20m`, `w6_m9_d384_s2`) for pinyin input methods. It performs three tasks in one model:

- **pinyin-to-sentence generation** (full pinyin, mixed abbreviation, or all initials) conditioned on left context;
- **reranking** of input-method candidates (librime with rime-ice in the Vime client);
- **phrase prediction** after the cursor.

Desktop `200M` and `800M` models remain in [Voltline/vimeml-zh-v2]({V2_REPO_URL}) and are not duplicated here. This is a custom PyTorch architecture (`tiny_gpt_zh_v3`), not a Transformers `AutoModel`. Code lives in `source/`; there is no `trust_remote_code`.

## Files

| Path | Contents |
| --- | --- |
| `20m/inference/` | FP32 `weights.pt` (tied `lm_head` stored once, MTP stripped), `config.json`, `tokenizer.model`, and `manifest.json` |
| `20m/coreml/ios18-int8-block32-kvbatch-v5/` | Batched KV-cache Core ML multifunction `.mlpackage` (`logits`, `scored`, `score`, `prefix`; `conv_layers = 0`, `has_qkv_conv = false`) — {coreml_status} |
| `20m/coreml/ios18-int8-block32/` | Stateless Core ML `.mlpackage` alignment reference — {coreml_status} |
| `20m/evaluation/summary.json` | Aggregate confirmation, descriptive, alignment, and device metrics; no benchmark text |
| `readings/vime_pinyin.dict.yaml` | Shared Rime-format pinyin reading dictionary |
| `source/` | Frozen VimeML Python source snapshot at the commit in `RELEASE.json` |
| `infer.py` | FP32 generation (full or `--incremental`), reranking, and single-BOS newline-joined prediction |
| `verify_release.py` | Verifies release inventory (`--hashes` also verifies SHA256 digests) |
| `RELEASE.json`, `SHA256SUMS.txt` | Complete inventory with byte counts and SHA256 digests |
| `LICENSE`, `LICENSE-EXCEPTION`, `NOTICE.md` | GPL-3.0-or-later, App Store exception, and data attribution |

{coreml_line}

## Model

| Item | Value |
| --- | --- |
| Architecture | `tiny_gpt_zh_v3`: 9 layers, `d_model = d_emb = 384`, pure fused 6:1 MQA (`Q = 6`, `KV = 1`, `head_dim = 64`), SwiGLU `960`, `RoPE` (`theta = 10000`), per-head `QK-norm`, Pre-RMSNorm (`1e-5`), no bias, 0 `ShortConv`, no `qkv_conv`, tied embeddings |
| Parameters | `17,776,896` (KV cache reduced to `1/6` of `vimeml-zh-v2-20m`) |
| Tokenizer | SentencePiece unigram, `12,288` pieces, SHA256 `68bd37c4…7e5a`; `pad 0, unk 1, bos 2, eos 3, CTX 4, READ 5, OUT 6, CONT 37` |
| Context | `128` tokens (`64` left-context characters at inference) |
| Checkpoint | `w6_m9_d384_s2-inc` (step `4,000`), SHA256 `{EXPECTED_CKPT_SHA256}` |
| Bundle manifest | SHA256 `{bundle_manifest_sha}` |
| Default incremental policy | `{default_policy}` (`cont_id = 37`, `max_active_syls = 7`, `min_lookahead_syls = 3`, `commit_margin = 0.8`, `hysteresis_eta = 0.6`, `cont_bias = -0.6`) |

## Training

1. Stage 1 base LM (`zh13-12k-fresh-s2-c128`, `844,730` updates).
2. 200M teacher KD (`90,000` updates).
3. Colloquial post-training (`colloq-c40`, `30,000` updates, same teacher).
4. New-word reuse (`rs-p05`, `10,000` updates, `PER/LOC/ORG` context reuse).
5. Incremental stability (`inc-kl`, `4,000` updates, `CONT_ID = 37`, KL stabilization).

## Test & blind confirmation (third opening of `r2`)
{deviation_note}
Reuses locked `inc-kl-r2`, `rs-p05`, and `colloq-c40` per-item rows from prior confirmations; `ime-standard-zh-v1-r1` `blind` full pinyin (`1,445` items) re-scored uniformly (`0` fallbacks). Clustered two-sided sign-flip (`20,000` permutations, `α = 0.05`) on pinyin sets; exact two-sided McNemar on Standard blind. `summary.json` SHA256: `{conf['summary_sha256']}`.

| Condition | Baseline | `v3-s2` | Diff (`+/−`) | `p` | Gate |
| --- | ---: | ---: | --- | ---: | --- |
| **H1a**: `colloq-r2` online `v3_cons_s7` `Flip ≥1c` vs `rs-p05` | `{h1_s7['baseline_flips']}` (`{h1_s7['baseline_flip_rate']:.2f}%`) | `{h1_s7['candidate_flips']}` (`{h1_s7['candidate_flip_rate']:.2f}%`) | `{h1_s7['net_flips']}` (`{h1_s7['diff_points']:+.2f}` pt) | `{h1_s7['p']:.3g}` | {_pf(dec['h1_cons_s7_flips_reduced_vs_rs_p05'])} |
| **H1b**: `colloq-r2` online `v3_s7_b12_g4` `Flip ≥1c` vs `rs-p05` | `{h1_g4['baseline_flips']}` (`{h1_g4['baseline_flip_rate']:.2f}%`) | `{h1_g4['candidate_flips']}` (`{h1_g4['candidate_flip_rate']:.2f}%`) | `{h1_g4['net_flips']}` (`{h1_g4['diff_points']:+.2f}` pt) | `{h1_g4['p']:.3g}` | {_pf(dec['h1_s7_b12_g4_flips_reduced_vs_rs_p05'])} |
| Guard 1a: `v3_cons_s7` online Top-1 vs `inc-kl-r2` | `{g1t['baseline_top1']:.2f}%` | `{g1t['candidate_top1']:.2f}%` | `{g1t['diff']:+.2f}` pt (`+{g1t['gained']}/−{g1t['lost']}`) | `{g1t['p']:.3g}` | {_pf(dec['g1_online_s7_top1_no_drop_vs_inc'])} |
| Guard 1b: `v3_cons_s7` online `Flip ≥1c` vs `inc-kl-r2` | `{g1f['baseline_flip_rate']:.2f}%` | `{g1f['candidate_flip_rate']:.2f}%` | `{g1f['diff_points']:+.2f}` pt | `{g1f['p']:.3g}` | {_pf(dec['g1_online_s7_flips_no_increase_vs_inc'])} |
| Guard 2a: `v3_s7_b12_g4` online Top-1 vs `rs-p05` | `{g2r['baseline_top1']:.2f}%` | `{g2r['candidate_top1']:.2f}%` | `{g2r['diff']:+.2f}` pt (`+{g2r['gained']}/−{g2r['lost']}`) | `{g2r['p']:.3g}` | {_pf(dec['g2_online_g4_top1_no_drop_vs_rs_p05'])} |
| Guard 2b: `v3_s7_b12_g4` online Top-1 vs `inc-kl-r2` (`≥ −1.5` pt) | `{g2i['baseline_top1']:.2f}%` | `{g2i['candidate_top1']:.2f}%` | `{g2i['diff']:+.2f}` pt (`+{g2i['gained']}/−{g2i['lost']}`) | `{g2i['p']:.3g}` | {_pf(dec['g2_online_g4_top1_margin_vs_inc'])} |
| Guard 3: `colloq-r2` full Top-1 vs `inc-kl-r2` | `{g3['baseline_top1']:.2f}%` | `{g3['candidate_top1']:.2f}%` | `{g3['diff']:+.2f}` pt | `{g3['p']:.3g}` | {_pf(dec['g3_colloq_r2_full_no_drop_vs_inc'])} |
| Guard 4: `public-r2` full Top-1 vs `inc-kl-r2` | `{g4['baseline_top1']:.2f}%` | `{g4['candidate_top1']:.2f}%` | `{g4['diff']:+.2f}` pt | `{g4['p']:.3g}` | {_pf(dec['g4_public_r2_full_no_drop_vs_inc'])} |
| Guard 5a: `newword B` full Top-1 vs `inc-kl-r2` | `{g5i['baseline_rate']:.2f}%` | `{g5i['candidate_rate']:.2f}%` | `{g5i['diff']:+.2f}` pt | `{g5i['p']:.3g}` | {_pf(dec['g5_newword_b_no_drop_vs_inc'])} |
| Guard 5b: `newword B` full Top-1 vs `colloq-c40` | `{g5c['baseline_rate']:.2f}%` | `{g5c['candidate_rate']:.2f}%` | `{g5c['diff']:+.2f}` pt | `{g5c['p']:.3g}` | {_pf(dec['g5_newword_b_above_c40'])} |
| Guard 6: `newword o` full Top-1 vs `inc-kl-r2` | `{g6['baseline_rate']:.2f}%` | `{g6['candidate_rate']:.2f}%` | `{g6['diff']:+.2f}` pt | `{g6['p']:.3g}` | {_pf(dec['g6_newword_o_no_drop_vs_inc'])} |
| Guard 7a: `Standard blind` full vs `zh-v1` | `1,355` (`93.77%`) | `1,365` (`94.46%`) | `+{g7v['top1']['gain']}/−{g7v['top1']['loss']}` | `{g7v['top1']['exact_mcnemar_p']:.3g}` | {_pf(dec['g7_standard_blind_no_drop_vs_v1'])} |
| Guard 7b: `Standard blind` full vs `inc-kl-r2` | `1,367` (`94.60%`) | `1,365` (`94.46%`) | `+{g7i['top1']['gain']}/−{g7i['top1']['loss']}` | `{g7i['top1']['exact_mcnemar_p']:.3g}` | {_pf(dec['g7_standard_blind_no_drop_vs_inc'])} |

## Mac Core ML `kvbatch-v5` & iPhone 13 Pro summary

- Mac alignment: `st_max <= 3.24e-5`, `kv_max <= 7.44e-5`; `search` 125 cases `124/125` rescored Top-1 (`gen 122/125`); Swift `incremental` 4 strategies `97.23%`, backspace `20/20`.
- iPhone 13 Pro (`240` items, `zh.pauseDelayMs = 0`, `cont_id = 37`):
  - `v2` (`cons_s7`): `120/240` (`50.00%`), `e2e p50/p90/p95 = 70.6 / 107.9 / 119.0 ms`, steady `phys_footprint` `51.25 MiB` (`ΔPeak +40.81 MiB`).
  - `v3` (`cons_s7`): `121/240` (`50.42%`, `0` freeze drop), `e2e p50/p90/p95 = 69.1 / 105.1 / 116.2 ms`, `Rime <= 60 ms` `99.6%`.
  - `v3` (`s7_b12_g4`): `122/240` (`50.83%`, `0` freeze drop), `e2e p50/p90/p95 = 63.6 / 98.2 / 109.0 ms`, `rescoreSkipped = 13.5%`, `13+` syl `60.3 / 95.9 ms`, 3×65s `p50` drift `−0.3 ms`, steady `phys_footprint` `30.17 MiB` (`ΔPeak +19.83 MiB`, `−51.4%`), backspace `20/20`.

## Use

```bash
pip install -r source/requirements.txt
python verify_release.py --hashes
python infer.py --keys woxiangchifan --context 今天中午
python infer.py --keys woxiangchifan --context 今天中午 --incremental --policy {default_policy}
python infer.py --context 我们明天一起去 --candidate 吃饭 --candidate 迟饭
python infer.py --context 我们明天一起去
```

## License

GPL-3.0-or-later with an App Store distribution exception (`LICENSE-EXCEPTION`). Applications bundling a model must display the license and the attribution in `NOTICE.md`.
"""


def _write_inventory(out_dir: Path, release_doc: dict) -> None:
    excluded = {".gitattributes", "RELEASE.json", "SHA256SUMS.txt"}
    files_meta = {}
    for p in sorted(out_dir.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(out_dir).as_posix()
        if rel in excluded:
            continue
        files_meta[rel] = {"bytes": p.stat().st_size, "sha256": _file_sha(p)}
    release_doc["files"] = files_meta
    release_path = out_dir / "RELEASE.json"
    release_path.write_text(
        json.dumps(release_doc, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    sums_lines = []
    for name in sorted(set(files_meta) | {"RELEASE.json"}):
        digest = files_meta[name]["sha256"] if name in files_meta else _file_sha(release_path)
        sums_lines.append(f"{digest}  {name}")
    (out_dir / "SHA256SUMS.txt").write_text("\n".join(sums_lines) + "\n", encoding="utf-8", newline="\n")


def build_release(
    *,
    repo_root: Path,
    inference_dir: Path,
    readings_path: Path,
    confirm_summary: Path,
    descriptive_json: Path | None,
    preflight_json: Path | None,
    out_dir: Path,
    stateless_coreml: Path | None = None,
    kvbatch5_coreml: Path | None = None,
    allow_pending_coreml: bool = False,
    default_policy: str = "v3_s7_b12_g4",
    allow_cons_s7_pass: bool = False,
    ship_g4_deviation: bool = False,
    allow_dirty: bool = False,
    allow_custom_hashes: bool = False,
    require_gate: bool = True,
) -> dict:
    repo_root = repo_root.resolve()
    inference_dir = inference_dir.resolve()
    readings_path = readings_path.resolve()
    confirm_summary = confirm_summary.resolve()
    descriptive_json = descriptive_json.resolve() if descriptive_json is not None else None
    preflight_json = preflight_json.resolve() if preflight_json is not None else None
    out_dir = out_dir.resolve()

    if out_dir.exists():
        raise SystemExit(f"Output directory already exists: {out_dir}")
    if (stateless_coreml is None) != (kvbatch5_coreml is None):
        raise SystemExit("Provide both --stateless-coreml and --kvbatch5-coreml, or neither.")
    has_coreml = stateless_coreml is not None and kvbatch5_coreml is not None
    if not has_coreml and not allow_pending_coreml:
        raise SystemExit("Core ML paths omitted; pass --allow-pending-coreml for a PyTorch-first build.")
    if not allow_dirty:
        dirty = _git(repo_root, "status", "--porcelain", "--untracked-files=no")
        if dirty:
            raise SystemExit(f"Repository has uncommitted tracked changes:\n{dirty}")
    source_commit = _git(repo_root, "rev-parse", "--short", "HEAD")

    inf_manifest, inf_manifest_sha = _verify_inference_bundle(inference_dir, allow_custom_hashes=allow_custom_hashes)
    ckpt_sha = inf_manifest["checkpoint_sha256"]
    tok_sha = inf_manifest["tokenizer_identity"]["tokenizer_model_sha256"]
    if not readings_path.is_file():
        raise SystemExit(f"Missing readings dictionary: {readings_path}")
    if not allow_custom_hashes and _file_sha(readings_path) != EXPECTED_READINGS_SHA256:
        raise SystemExit(f"Readings SHA256 mismatch: {_file_sha(readings_path)} != {EXPECTED_READINGS_SHA256}")

    summary_data = json.loads(confirm_summary.read_text(encoding="utf-8"))
    if not allow_custom_hashes:
        if EXPECTED_SUMMARY_SHA256 != "EXPECTED_SUMMARY_SHA256_PLACEHOLDER":
            if _file_sha(confirm_summary) != EXPECTED_SUMMARY_SHA256:
                raise SystemExit("confirm summary SHA256 mismatch")
        if descriptive_json is not None and EXPECTED_DESCRIPTIVE_SHA256 != "EXPECTED_DESCRIPTIVE_SHA256_PLACEHOLDER":
            if _file_sha(descriptive_json) != EXPECTED_DESCRIPTIVE_SHA256:
                raise SystemExit("descriptive.json SHA256 mismatch")
        if preflight_json is not None and EXPECTED_PREFLIGHT_SHA256 != "EXPECTED_PREFLIGHT_SHA256_PLACEHOLDER":
            if _file_sha(preflight_json) != EXPECTED_PREFLIGHT_SHA256:
                raise SystemExit("preflight.json SHA256 mismatch")

    gate_meta = _validate_policy_gate(
        summary_data["decision"],
        default_policy=default_policy,
        allow_cons_s7_pass=allow_cons_s7_pass,
        ship_g4_deviation=ship_g4_deviation,
        require_gate=require_gate,
    )

    coreml_shas = None
    coreml_status = "pending_mac_attach"
    if has_coreml:
        _, stateless_sha = _verify_coreml_dir(stateless_coreml.resolve(), inf_manifest_sha, ckpt_sha, tok_sha, False)
        _, kvbatch5_sha = _verify_coreml_dir(kvbatch5_coreml.resolve(), inf_manifest_sha, ckpt_sha, tok_sha, True)
        coreml_shas = {"stateless_int8": stateless_sha, "kvbatch_v5_int8": kvbatch5_sha}
        coreml_status = "attached"

    out_dir.mkdir(parents=True, exist_ok=False)
    for fname in ("LICENSE", "LICENSE-EXCEPTION"):
        shutil.copyfile(repo_root / fname, out_dir / fname)

    dst_readings = out_dir / "readings"
    dst_readings.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(readings_path, dst_readings / "vime_pinyin.dict.yaml")

    dst_inf = out_dir / "20m/inference"
    dst_inf.mkdir(parents=True, exist_ok=True)
    for fname in ("config.json", "manifest.json", "tokenizer.model", "weights.pt"):
        shutil.copyfile(inference_dir / fname, dst_inf / fname)

    if has_coreml:
        _copy_coreml(stateless_coreml.resolve(), out_dir / "20m/coreml/ios18-int8-block32")
        _copy_coreml(kvbatch5_coreml.resolve(), out_dir / "20m/coreml/ios18-int8-block32-kvbatch-v5")

    _extract_source_snapshot(repo_root, out_dir / "source")

    eval_doc = _build_eval_doc(confirm_summary, descriptive_json, preflight_json, gate_meta, coreml_status)
    eval_dir = out_dir / "20m/evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)
    (eval_dir / "summary.json").write_text(
        json.dumps(eval_doc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    (out_dir / ".gitattributes").write_text(GITATTRIBUTES_TEXT, encoding="utf-8", newline="\n")
    (out_dir / "verify_release.py").write_text(VERIFY_RELEASE_PY, encoding="utf-8", newline="\n")
    (out_dir / "infer.py").write_text(
        INFER_PY_TEMPLATE.replace("__DEFAULT_POLICY__", default_policy), encoding="utf-8", newline="\n"
    )
    (out_dir / "NOTICE.md").write_text(NOTICE_MD, encoding="utf-8", newline="\n")
    (out_dir / "README.md").write_text(
        _render_readme(default_policy, coreml_status, eval_doc, gate_meta, inf_manifest_sha),
        encoding="utf-8",
        newline="\n",
    )

    cfg = json.loads((inference_dir / "config.json").read_text(encoding="utf-8"))
    release_doc = {
        "format": "vimeml_hf_release_v1",
        "repo_id": REPO_ID,
        "license": "gpl-3.0-or-later",
        "model_version": MODEL_VERSION,
        "desktop_models_repo": V2_REPO_URL,
        "models": {
            "20m": {
                "release_name": RELEASE_NAME,
                "arm": DEFAULT_ARM,
                "checkpoint_sha256": ckpt_sha,
                "bundle_manifest_sha256": inf_manifest_sha,
                "coreml_status": coreml_status,
                "coreml_manifest_sha256": coreml_shas,
                "default_incremental_policy": default_policy,
                "cont_id": CONT_ID,
                "release_gate_record": gate_meta,
                "training_source_commit": source_commit,
                "updated_utc_date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            }
        },
        "architecture": {
            "name": "tiny_gpt_zh_v3",
            "n_layers": cfg["n_layers"],
            "d_model": cfg["d_model"],
            "d_emb": cfg["d_emb"],
            "n_heads": cfg["n_heads"],
            "n_kv_heads": cfg["n_kv_heads"],
            "d_ff": cfg["d_ff"],
            "vocab_size": cfg["vocab_size"],
            "context_length": cfg["context_length"],
            "parameter_count": inf_manifest["parameter_count"],
        },
        "source_repository": SOURCE_REPO,
        "source_commit": source_commit,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    _write_inventory(out_dir, release_doc)
    verified = _run_verify_release(out_dir)
    return {
        "repo_id": REPO_ID,
        "source_commit": source_commit,
        "coreml_status": coreml_status,
        "default_policy": default_policy,
        "verified_files": verified["verified_files"],
        "out_dir": str(out_dir),
    }


def attach_coreml(
    *,
    base_dir: Path,
    stateless_coreml: Path,
    kvbatch5_coreml: Path,
    out_dir: Path,
) -> dict:
    base_dir = base_dir.resolve()
    stateless_coreml = stateless_coreml.resolve()
    kvbatch5_coreml = kvbatch5_coreml.resolve()
    out_dir = out_dir.resolve()
    if out_dir.exists():
        raise SystemExit(f"Output directory already exists: {out_dir}")
    base_release = json.loads((base_dir / "RELEASE.json").read_text(encoding="utf-8"))
    if base_release.get("repo_id") != REPO_ID or base_release.get("format") != "vimeml_hf_release_v1":
        raise SystemExit(f"Unexpected base RELEASE.json in {base_dir}")

    inf_dir = base_dir / "20m/inference"
    inf_manifest, inf_manifest_sha = _verify_inference_bundle(inf_dir, allow_custom_hashes=True)
    ckpt_sha = inf_manifest["checkpoint_sha256"]
    tok_sha = inf_manifest["tokenizer_identity"]["tokenizer_model_sha256"]
    _, stateless_sha = _verify_coreml_dir(stateless_coreml, inf_manifest_sha, ckpt_sha, tok_sha, False)
    _, kvbatch5_sha = _verify_coreml_dir(kvbatch5_coreml, inf_manifest_sha, ckpt_sha, tok_sha, True)

    shutil.copytree(
        base_dir,
        out_dir,
        ignore=shutil.ignore_patterns(".cache", "__pycache__", "*.pyc", ".gitattributes"),
    )
    if (out_dir / "20m/coreml").exists():
        shutil.rmtree(out_dir / "20m/coreml")
    _copy_coreml(stateless_coreml, out_dir / "20m/coreml/ios18-int8-block32")
    _copy_coreml(kvbatch5_coreml, out_dir / "20m/coreml/ios18-int8-block32-kvbatch-v5")
    (out_dir / ".gitattributes").write_text(GITATTRIBUTES_TEXT, encoding="utf-8", newline="\n")

    eval_path = out_dir / "20m/evaluation/summary.json"
    eval_doc = json.loads(eval_path.read_text(encoding="utf-8"))
    eval_doc["coreml_status"] = "attached"
    eval_path.write_text(json.dumps(eval_doc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")

    model_meta = base_release["models"]["20m"]
    model_meta["coreml_status"] = "attached"
    model_meta["coreml_manifest_sha256"] = {
        "stateless_int8": stateless_sha,
        "kvbatch_v5_int8": kvbatch5_sha,
    }
    model_meta["updated_utc_date"] = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    base_release["created_utc"] = datetime.now(timezone.utc).isoformat()
    (out_dir / "README.md").write_text(
        _render_readme(
            model_meta["default_incremental_policy"],
            "attached",
            eval_doc,
            model_meta["release_gate_record"],
            inf_manifest_sha,
        ),
        encoding="utf-8",
        newline="\n",
    )
    _write_inventory(out_dir, base_release)
    verified = _run_verify_release(out_dir)
    return {
        "repo_id": REPO_ID,
        "mode": "attach_coreml",
        "source_commit": verified["source_commit"],
        "verified_files": verified["verified_files"],
        "out_dir": str(out_dir),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo-root", type=Path, default=ROOT)
    parser.add_argument("--attach-coreml", action="store_true", help="Attach Core ML packages to an existing release snapshot.")
    parser.add_argument("--base-dir", type=Path, help="Local Voltline/vimeml-zh-v3 snapshot for --attach-coreml.")
    parser.add_argument("--inference-dir", type=Path, default=ROOT / "artifacts/releases/vimeml-zh-v3-20m/inference")
    parser.add_argument("--readings", type=Path, default=ROOT / "outputs/zh-readings/dict/vime_pinyin.dict.yaml")
    parser.add_argument("--confirm-summary", type=Path, default=ROOT / "outputs/benchmarks/zh-v3-20m-confirmation/run-01/summary.json")
    parser.add_argument("--descriptive-json", type=Path, default=ROOT / "outputs/benchmarks/zh-v3-20m-confirmation/run-01/descriptive.json")
    parser.add_argument("--preflight-json", type=Path, default=ROOT / "outputs/benchmarks/zh-v3-20m-confirmation/run-01/preflight.json")
    parser.add_argument("--stateless-coreml", type=Path)
    parser.add_argument("--kvbatch5-coreml", type=Path)
    parser.add_argument("--allow-pending-coreml", action="store_true")
    parser.add_argument("--default-policy", choices=DEFAULT_POLICY_CHOICES, default="v3_s7_b12_g4")
    parser.add_argument("--allow-cons-s7-pass", action="store_true")
    parser.add_argument("--ship-g4-deviation", action="store_true")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--allow-custom-hashes", action="store_true")
    parser.add_argument("--upload", action="store_true")
    parser.add_argument("--commit-message", default="Publish vimeml-zh-v3-20m release")
    args = parser.parse_args()

    if args.attach_coreml:
        if args.stateless_coreml is None or args.kvbatch5_coreml is None:
            raise SystemExit("--attach-coreml requires --stateless-coreml and --kvbatch5-coreml.")
        if args.base_dir is not None:
            base_dir = args.base_dir
        else:
            from huggingface_hub import snapshot_download

            base_dir = Path(snapshot_download(repo_id=REPO_ID, repo_type="model"))
        result = attach_coreml(
            base_dir=base_dir,
            stateless_coreml=args.stateless_coreml,
            kvbatch5_coreml=args.kvbatch5_coreml,
            out_dir=args.out_dir,
        )
    else:
        result = build_release(
            repo_root=args.repo_root,
            inference_dir=args.inference_dir,
            readings_path=args.readings,
            confirm_summary=args.confirm_summary,
            descriptive_json=args.descriptive_json if args.descriptive_json and args.descriptive_json.is_file() else None,
            preflight_json=args.preflight_json if args.preflight_json and args.preflight_json.is_file() else None,
            out_dir=args.out_dir,
            stateless_coreml=args.stateless_coreml,
            kvbatch5_coreml=args.kvbatch5_coreml,
            allow_pending_coreml=args.allow_pending_coreml,
            default_policy=args.default_policy,
            allow_cons_s7_pass=args.allow_cons_s7_pass,
            ship_g4_deviation=args.ship_g4_deviation,
            allow_dirty=args.allow_dirty,
            allow_custom_hashes=args.allow_custom_hashes,
            require_gate=args.upload,
        )

    if args.upload:
        token = os.environ.get("HF_TOKEN")
        if not token:
            raise SystemExit("HF_TOKEN environment variable is required with --upload.")
        from huggingface_hub import HfApi

        api = HfApi(token=token)
        api.create_repo(repo_id=REPO_ID, repo_type="model", private=False, exist_ok=True)
        info = api.upload_folder(
            repo_id=REPO_ID,
            repo_type="model",
            folder_path=str(args.out_dir.resolve()),
            commit_message=args.commit_message,
            delete_patterns=["20m/coreml/**"] if args.attach_coreml else None,
        )
        result["upload"] = str(info)

    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
