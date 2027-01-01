"""Build, attach Core ML to, verify, and optionally upload `Voltline/vimeml-ja-v7` (`20m/`).

Mobile-only release repository for `vimeml-ja-v7-20m` (`jv7_m8_d384_s1`, 8L `d=384` pure fused MQA,
`RoPE + QK-norm`, 0 `ShortConv`, `16,326,016` params, `kvbatch-v5` / `VML2` contract). Desktop `200m/`
remains in `Voltline/vimeml-ja-v6`.

Two supported workflows:
1. Initial build (PyTorch + evaluation + reading index + clean `source/` snapshot):
   python -X utf8 scripts/ja/deployment/build_hf_release_ja_v7_20m.py \
     --allow-pending-coreml \
     --out-dir artifacts/releases/hf-vimeml-ja-v7

2. Attach Mac-built Core ML `INT8 block-32` `.mlpackage` folders to an existing snapshot:
   HF_TOKEN=... python -X utf8 scripts/ja/deployment/build_hf_release_ja_v7_20m.py \
     --attach-coreml \
     --stateless-coreml <path-to-stateless-int8> \
     --kvbatch5-coreml <path-to-kvbatch-v5-int8-merged> \
     --out-dir artifacts/releases/hf-vimeml-ja-v7-with-coreml \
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
REPO_ID = "Voltline/vimeml-ja-v7"
V6_REPO_URL = "https://huggingface.co/Voltline/vimeml-ja-v6"
SOURCE_REPO = "https://github.com/Voltline/VimeML"
MODEL_VERSION = "ja-v7"
RELEASE_NAME = "vimeml-ja-v7-20m"
DEFAULT_ARM = "jv7_m8_d384_s1"
EXPECTED_CKPT_SHA256 = "d1f5b8c651c5b3395921b772e31c38e9015acf0437f10b1ed19c7805644bebd5"
EXPECTED_BUNDLE_MANIFEST_SHA256 = "96047a5a770037e14dcc1b2f69e57634fa469b3c9a39d59c23d481d1c62687c5"
EXPECTED_TOKENIZER_SHA256 = "61d71460606eed32f0a976611e5fde0dca12efeecb413c516838911a49d3aa53"
EXPECTED_READINGS_SHA256 = "b60c485d7ba29aa89d375e60467f94a3567e0c48718e9df2bd7a8c9cb16bde5b"
EXPECTED_SUMMARY_SHA256 = "f49210d51bf267a3eebf939f890c939c041f21469a5e8386379abb8f92b2f0e0"
EXPECTED_PREFLIGHT_SHA256 = "a5d652e919ca011027cf033ee4ed2d6dd29e3c59e640a65622e94de848fa8dac"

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

INFER_PY = '''"""FP32 Japanese kana-to-text generation and candidate reranking for vimeml-ja-v7-20m.

  python infer.py --kana きょうはいいてんきですね --context また --candidate 今日はいい天気ですね
  python infer.py --kana きょうはいいてんきですね --context また
  python infer.py --context また --candidate 今日はいい天気ですね --candidate 今日は良い天気ですね
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "20m/inference"
BEAM, TOPK, LAMBDA = 16, 10, 1.6


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--context", default="", help="Text left of the cursor.")
    parser.add_argument("--kana", help="Hiragana/katakana reading to convert.")
    parser.add_argument("--readings", type=Path, default=ROOT / "readings/kana-index.json",
                        help="Bundled kana reading index JSON.")
    parser.add_argument("--candidate", action="append", default=[],
                        help="Candidate string to merge and/or rerank; repeat for multiple.")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="cpu", help="cpu or cuda.")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("threads must be positive.")
    if not args.kana and not args.candidate:
        parser.error("Provide --kana and/or --candidate.")

    sys.path.insert(0, str(ROOT / "source/src"))
    import torch
    from vimeml.benchmarks import kana_gen_ja
    from vimeml.deployment import ja_search
    from vimeml.deployment.zh_torch_backend import ModelBatchBackend
    from vimeml.deployment.zh_v3_coreml import BundleLMZhV3

    torch.set_num_threads(args.threads)
    device = args.device
    bundle = BundleLMZhV3(MODEL_DIR)
    model, sp = bundle.model.float().eval().to(device), bundle.processor

    if args.kana:
        index = ja_search.KanaIndex.load(args.readings)
        reading = ja_search.to_hiragana(args.kana)
        ranked, stats = ja_search.search(
            ModelBatchBackend(model, device), sp, index, reading, args.context,
            beam=BEAM, topk=TOPK, search_mode="constrained",
        )
        merged = []
        seen = set()
        for text, _, _ in ranked:
            if text not in seen:
                seen.add(text)
                merged.append(text)
        for cand in args.candidate:
            if cand not in seen:
                seen.add(cand)
                merged.append(cand)
        gen_scores = kana_gen_ja.task_scores(model, sp, reading, args.context, merged, device) if merged else []
        lm_scores = kana_gen_ja.lm_scores_safe(model, sp, args.context, merged, device) if merged else []
        rows = []
        for i, text in enumerate(merged):
            gs = gen_scores[i]
            ls = lm_scores[i]
            fs = (gs + LAMBDA * ls) if (gs is not None and ls is not None) else None
            rows.append({
                "text": text,
                "gen_score": None if gs is None else round(float(gs), 6),
                "lm_score": None if ls is None else round(float(ls), 6),
                "final_score": None if fs is None else round(float(fs), 6),
            })
        rows.sort(key=lambda r: (r["final_score"] is None, -(r["final_score"] or 0.0)))
        result = {
            "kana": reading,
            "context": args.context,
            "generated_count": len(ranked),
            "search_mode": getattr(stats, "mode", "constrained"),
            "candidates": rows,
        }
    else:
        lm_scores = kana_gen_ja.lm_scores_safe(model, sp, args.context, args.candidate, device)
        rows = [
            {"candidate": c, "log_probability_sum": None if s is None else round(float(s), 6)}
            for c, s in zip(args.candidate, lm_scores)
        ]
        rows.sort(key=lambda r: (r["log_probability_sum"] is None, -(r["log_probability_sum"] or 0.0)))
        result = {"context": args.context, "ranked_candidates": rows}
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
'''

NOTICE_MD = """# Licensing and attribution

The `vimeml-ja-v7-20m` weights, tokenizer, Core ML packages (when attached), reading index, and the included VimeML code are licensed under the GNU General Public License version 3 or (at your option) any later version. `LICENSE-EXCEPTION` adds a permission for conveyance through application distribution services such as the App Store. The license text is in `LICENSE`.

## Training data attribution

Applications that bundle a model from this repository must show the model license and the following attribution. Each corpus has its own terms, independent of the model license. This repository contains no training text.

| Source | Terms | Link |
| --- | --- | --- |
| FineWeb2-Edu Japanese (Yuichi Tateno; derived from FineWeb2 and Common Crawl) | ODC-By 1.0, subject to the Common Crawl Terms of Use | https://huggingface.co/datasets/hotchpotch/fineweb-2-edu-japanese |
| Tatoeba Japanese sentences (Tatoeba contributors) | CC BY 2.0 FR unless marked CC0 | https://tatoeba.org/en/terms_of_use |
| RealPersonaChat (nu-dialogue) | CC BY-SA 4.0 | https://github.com/nu-dialogue/real-persona-chat |
| Multi-Relational Multi-Party Chat Corpus (nu-dialogue) | CC BY-SA 4.0 | https://github.com/nu-dialogue/multi-relational-multi-party-chat-corpus |
| FineWeb2 `jpn_Jpan` (Hugging Face; derived from Common Crawl) | ODC-By 1.0, subject to the Common Crawl Terms of Use | https://huggingface.co/datasets/HuggingFaceFW/fineweb-2 |
| `unidic-lite` (UniDic) | BSD 3-Clause / GPL / LGPL | https://github.com/polm/unidic-lite |
| SudachiDict | Apache-2.0 | https://github.com/WorksApplications/SudachiDict |

`vimeml-ja-v7-20m` trains on the same frozen Japanese corpora and `vimeml-ja-v6-200m` teacher distillation targets as `vimeml-ja-v6-20m`, adding no new training corpus.

## Evaluation-only sources

WRIME (CC BY-NC-ND 4.0) and JMultiWOZ (CC BY-SA 4.0) were used for evaluation only; this repository distributes aggregate metrics, not their text or candidate pools.

## Third-party software

SentencePiece and other runtime dependencies are installed separately and keep their upstream licenses. `source/` is the unchanged snapshot of the recorded source commit.
"""

COREML_METRICS = {
    "format": KVBATCH5_FORMAT,
    "compute_units": "CPU_ONLY",
    "compute_precision": "fp32",
    "kv_precision": "fp32",
    "weights_recipe": "int8-b32",
    "kv_layers": 8,
    "kv_heads": 1,
    "head_dim": 64,
    "conv_layers": 0,
    "has_qkv_conv": False,
    "mlmodelc_bytes": 19647544,
    "mlmodelc_mib": 18.74,
    "mac_check_stateless_max_abs": 3.24e-5,
    "mac_check_traced_kv_max_abs": 3.53e-5,
    "mac_build_kv_src_max_abs": 4.10e-5,
    "mac_build_kv_int8_max_abs": 3.24e-5,
    "mac_fixture_step_max_abs": 1.43e-5,
    "mac_fixture_score_max_abs": 3.13e-5,
    "mac_fixture_order": "8/8",
    "mac_search_125": {"shown_top1": 124, "rescored_top1": 122, "cases": 125, "max_final_diff": 1.724},
    "mac_p50_search_score_ms": [60.1, 27.6],
    "mac_p48_p50_ms": {
        "prompt_prefix": 2.32,
        "extend_1": 0.88,
        "scored_b16": 2.77,
        "scored_b12": 2.64,
        "score_b16": 14.43,
        "score_b4": 4.98,
    },
    "mac_p80_p50_ms": {
        "prompt_prefix": 3.72,
        "scored_b12": 2.72,
        "score_b16": 14.70,
        "score_b4": 5.19,
    },
    "mac_loadorder_score_prefix_scored_peak_mib": [42.2, 42.1, 15.3],
    "iphone_13_pro": {
        "swift_search_125": {"shown_top1": 124, "rescored_top1": 122, "cases": 125},
        "rerank_p50_p90_p95_ms": [28.97, 50.05, 60.77],
        "rerank_vs_v6_p50_pct": -14.0,
        "rerank_le60_pct": 94.1,
        "generate_and_merge_p50_p90_p95_ms": [129.49, 233.50, 282.68],
        "generate_and_merge_vs_v6_p50_pct": -18.3,
        "standalone_after_scored_mib": 51.5,
        "standalone_peak_mib": 78.7,
        "standalone_delta_peak_mib": 35.5,
        "delta_peak_vs_v6_mib": -13.2,
        "thermal_3x65s_rerank_p50_b1_to_b3_ms": [21.75, 23.05],
        "thermal_3x65s_pause_p50_b1_to_b3_ms": [99.39, 104.91],
        "thermal_3x65s_rerank_le60_pct": [100.0, 100.0],
        "thermal_3x65s_end_mb_and_delta_peak_mib": [34.9, 35.5],
        "v6_20m_reference": {
            "rerank_p50_p90_p95_ms": [33.70, 58.81, 70.86],
            "rerank_le60_pct": 90.8,
            "generate_and_merge_p50_p90_p95_ms": [158.56, 293.62, 361.24],
            "standalone_after_scored_mib": 69.5,
            "standalone_peak_mib": 91.8,
            "standalone_delta_peak_mib": 48.7,
            "thermal_3x65s_rerank_p50_b1_to_b3_ms": [25.64, 26.99],
            "thermal_3x65s_pause_p50_b1_to_b3_ms": [121.75, 125.80],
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


def _build_eval_doc(
    confirm_summary: Path,
    preflight_json: Path | None,
    inf_manifest: dict,
    coreml_status: str,
) -> dict:
    s = json.loads(confirm_summary.read_text(encoding="utf-8"))
    summary_sha = _file_sha(confirm_summary)
    pre_sha = _file_sha(preflight_json) if preflight_json is not None else None
    preflight = json.loads(preflight_json.read_text(encoding="utf-8")) if preflight_json is not None else None
    return {
        "format": "vimeml_public_evaluation_ja_v7",
        "model": RELEASE_NAME,
        "arm": DEFAULT_ARM,
        "checkpoint_sha256": EXPECTED_CKPT_SHA256,
        "released_utc_date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "desktop_models_repo": V6_REPO_URL,
        "runtime_contract": "kvbatch-v5 / VML2",
        "v3_state_shape": inf_manifest.get("v3_state_shape"),
        "coreml_status": coreml_status,
        "lineage": [
            "ja-v7 Wave 1 Stage 1 base LM (jv7_m8_d384_s1, 8L d=384 Q=6/KV=1 ff=960, RoPE + QK-norm, 0 ShortConv)",
            "ja-v7 reading post-training (read)",
            "vimeml-ja-v6-200m teacher KD (kd)",
            "colloq-c40 (30,000 updates, D4/D5 readings)",
        ],
        "test_confirmation": {
            "use": (
                "third opening of ime-kana-ja-v1 test and ime-kana-ja-colloq-v1 test "
                "(after v6-20m and v6-200m on 2026-11-28), executed once under preregistered plan"
            ),
            "decision": s["decision"],
            "summary_sha256": summary_sha,
            "preflight_sha256": pre_sha,
            "settings": s.get("settings"),
            "search_fallbacks": s.get("search_fallbacks"),
            "preflight": _strip_cluster_ids(preflight),
            "h1": _strip_cluster_ids(s["h1"]),
            "guard_kana_lenient_vs_c40": _strip_cluster_ids(s["guard_kana_lenient_vs_c40"]),
            "guard_colloq_lenient_vs_c40": _strip_cluster_ids(s["guard_colloq_lenient_vs_c40"]),
            "h2": _strip_cluster_ids(s["h2"]),
            "descriptive": _strip_cluster_ids(s.get("descriptive")),
            "table": _strip_cluster_ids(s["table"]),
        },
        "coreml": COREML_METRICS,
        "benchmark_labels": (
            "ime-kana-ja-v1: WRIME (400) + JMultiWOZ (200), 59 clusters; "
            "ime-kana-ja-colloq-v1: 600 colloquial spans with automatic LLM-confirmed readings"
        ),
    }


def _render_readme(coreml_status: str, eval_doc: dict, bundle_manifest_sha: str) -> str:
    conf = eval_doc["test_confirmation"]
    dec = conf["decision"]
    h1 = conf["h1"]
    gk = conf["guard_kana_lenient_vs_c40"]
    gc = conf["guard_colloq_lenient_vs_c40"]
    h2 = conf["h2"]
    tk = conf["table"]["kana"]
    tc = conf["table"]["colloq"]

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
            "are pending macOS attachment via `scripts/ja/deployment/build_hf_release_ja_v7_20m.py --attach-coreml`."
        )

    return f"""---
language:
- ja
license: gpl-3.0
pipeline_tag: text-generation
tags:
- pytorch
- coreml
- japanese
- kana-kanji
- input-method
- causal-lm
- mqa
- rope
- contextual-reranking
- tiny-gpt
---

# VimeML Japanese v7 (`vimeml-ja-v7-20m`)

VimeML Japanese v7 ships the mobile Japanese pure fused-MQA model (`vimeml-ja-v7-20m`, `jv7_m8_d384_s1-c40`), migrating mobile Japanese generation and AzooKey candidate reranking to the same `tiny_gpt_zh_v3` / `kvbatch-v5` (`VML2`) runtime contract used by `vimeml-zh-v3-20m`.

Desktop `200M` remains in [Voltline/vimeml-ja-v6]({V6_REPO_URL}) (`200m/`). This is a custom PyTorch architecture (`tiny_gpt_zh_v3`), not a Transformers `AutoModel`. Code lives in `source/`; there is no `trust_remote_code`.

## Files

| Path | Contents |
| --- | --- |
| `20m/inference/` | FP32 `weights.pt` (tied `lm_head` stored once), `config.json`, `tokenizer.model`, and `manifest.json` |
| `20m/coreml/ios18-int8-block32-kvbatch-v5/` | Batched KV-cache Core ML multifunction `.mlpackage` (`logits`, `scored`, `score`, `prefix`; `kv_layers = 8`, `kv_heads = 1`, `conv_layers = 0`) — {coreml_status} |
| `20m/coreml/ios18-int8-block32/` | Stateless Core ML `.mlpackage` alignment reference — {coreml_status} |
| `20m/evaluation/summary.json` | Aggregate confirmation, alignment, and device metrics; no benchmark text |
| `readings/kana-index.json` | Shared Japanese kana reading index (UniDic-lite + SudachiDict, D4/D5) |
| `source/` | Frozen VimeML Python source snapshot at the commit in `RELEASE.json` |
| `infer.py` | FP32 kana-to-text constrained beam generation and candidate reranking |
| `verify_release.py` | Verifies release inventory (`--hashes` also verifies SHA256 digests) |
| `RELEASE.json`, `SHA256SUMS.txt` | Complete inventory with byte counts and SHA256 digests |
| `LICENSE`, `LICENSE-EXCEPTION`, `NOTICE.md` | GPL-3.0-or-later, App Store exception, and data attribution |

{coreml_line}

## Model

| Item | Value |
| --- | --- |
| Architecture | `tiny_gpt_zh_v3`: 8 layers, `d_model = d_emb = 384`, pure fused 6:1 MQA (`Q = 6`, `KV = 1`, `head_dim = 64`), SwiGLU `960`, `RoPE` (`theta = 10000`), per-head `QK-norm`, Pre-RMSNorm (`1e-5`), no bias, 0 `ShortConv`, no `qkv_conv`, tied embeddings |
| Parameters | `16,326,016` |
| Tokenizer | SentencePiece unigram, `12,288` pieces (same as `v6`), SHA256 `61d71460…aa53` |
| Context | `128` tokens |
| Checkpoint | `jv7_m8_d384_s1-c40` (step `30,000`), SHA256 `{EXPECTED_CKPT_SHA256}` |
| Bundle manifest | SHA256 `{bundle_manifest_sha}` |
| Runtime contract | `kvbatch-v5` / `VML2` (`beam = 16`, `topk = 10`, `lambda = 1.6`, `constrained`) |

## Test confirmation (third opening of `ime-kana-ja-v1` & `ime-kana-ja-colloq-v1`)

Executed once (`run-01`, `0` search fallbacks). Two-sided `α = 0.05` cluster sign-flip on `kana` (59 clusters) and item-level pairing on `colloq`. `summary.json` SHA256: `{conf['summary_sha256']}`.

| Condition | Baseline | `jv7-20m` | Net (`+/−`) | `p` | Gate |
| --- | ---: | ---: | --- | ---: | --- |
| **H1**: `kana` lenient Top-1 vs V4.2 rerank | `510/600` (`85.00%`) | `526/600` (`87.67%`) | `{h1['net']:+d}` (`+{h1['gain']}/−{h1['loss']}`) | `{h1['p']:.4g}` | {_pf(dec['h1'])} |
| **Guard 1**: `kana` lenient Top-1 vs `v6-20m` (`c40`) | `528/600` (`88.00%`) | `526/600` (`87.67%`) | `{gk['net']:+d}` (`+{gk['gain']}/−{gk['loss']}`) | `{gk['p']:.4g}` | {_pf(dec['kana_lenient_not_below_c40'])} |
| **Guard 2**: `colloq` lenient Top-1 vs `v6-20m` (`c40`) | `537/600` (`89.50%`) | `538/600` (`89.67%`) | `{gc['net']:+d}` (`+{gc['gain']}/−{gc['loss']}`) | `{gc['p']:.4g}` | {_pf(dec['colloq_lenient_not_below_c40'])} |
| **H2** (claim only): `kana` lenient Top-1 vs `v6-20m` | `528/600` (`88.00%`) | `526/600` (`87.67%`) | `{h2['net']:+d}` (`+{h2['gain']}/−{h2['loss']}`) | `{h2['p']:.4g}` | Not met |

Exact Top-1 (descriptive): `kana` `jv7 {tk['jv7']['exact_top1']['hits']}/600 ({tk['jv7']['exact_top1']['rate']:.2f}%)` vs `c40 {tk['c40']['exact_top1']['hits']}/600` and `V4.2 {tk['v42']['exact_top1']['hits']}/600`; `colloq` `jv7 {tc['jv7']['exact_top1']['hits']}/600 ({tc['jv7']['exact_top1']['rate']:.2f}%)` vs `c40 {tc['c40']['exact_top1']['hits']}/600` and `V4.2 {tc['v42']['exact_top1']['hits']}/600`. No accuracy-superiority claim is made over `vimeml-ja-v6-20m`.

## Mac Core ML `kvbatch-v5` & iPhone 13 Pro summary

- Mac alignment: `stateless_max_abs = 3.24e-5`, `traced_kv_max_abs = 3.53e-5`, `kv_int8_max_abs = 3.24e-5`; `fixture` `8/8`; `search` 125 cases `shown 124/125`, `rescored 122/125`; `.mlmodelc` `18.74 MiB` (`19,647,544` bytes).
- iPhone 13 Pro (Release `-O`, paired against `ja_v6_20m`):
  - `rerank` `p50/p90/p95 = 28.97 / 50.05 / 60.77 ms` (`−14.0%` vs `v6` `33.70 ms`), `<= 60 ms` `94.1%` (`v6` `90.8%`).
  - `generateAndMerge` `p50/p90/p95 = 129.49 / 233.50 / 282.68 ms` (`−18.3%` vs `v6` `158.56 ms`).
  - Standalone 2 ms `phys_footprint`: `after_scored 51.5 MiB` (`v6` `69.5`), `ΔPeak 35.5 MiB` (`−13.2 MiB / −27.1%` vs `v6` `48.7 MiB`).
  - 3×65s sustained input: `rerank p50` `21.75 → 23.05 ms` (`100% <= 60 ms`), `pause p50` `99.39 → 104.91 ms`.

## Use

```bash
pip install -r source/requirements.txt
python verify_release.py --hashes
python infer.py --kana きょうはいいてんきですね --context また --candidate 今日はいい天気ですね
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
    preflight_json: Path | None,
    out_dir: Path,
    stateless_coreml: Path | None = None,
    kvbatch5_coreml: Path | None = None,
    allow_pending_coreml: bool = False,
    allow_dirty: bool = False,
    allow_custom_hashes: bool = False,
    require_gate: bool = True,
) -> dict:
    repo_root = repo_root.resolve()
    inference_dir = inference_dir.resolve()
    readings_path = readings_path.resolve()
    confirm_summary = confirm_summary.resolve()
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
        raise SystemExit(f"Missing readings index: {readings_path}")
    if not allow_custom_hashes and _file_sha(readings_path) != EXPECTED_READINGS_SHA256:
        raise SystemExit(f"Readings SHA256 mismatch: {_file_sha(readings_path)} != {EXPECTED_READINGS_SHA256}")

    summary_data = json.loads(confirm_summary.read_text(encoding="utf-8"))
    if not allow_custom_hashes:
        if _file_sha(confirm_summary) != EXPECTED_SUMMARY_SHA256:
            raise SystemExit("confirm summary SHA256 mismatch")
        if preflight_json is not None and _file_sha(preflight_json) != EXPECTED_PREFLIGHT_SHA256:
            raise SystemExit("preflight.json SHA256 mismatch")
    if require_gate and not bool(summary_data["decision"].get("passed")):
        raise SystemExit(f"Confirmation decision.passed is False: {summary_data['decision']}")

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
    shutil.copyfile(readings_path, dst_readings / "kana-index.json")

    dst_inf = out_dir / "20m/inference"
    dst_inf.mkdir(parents=True, exist_ok=True)
    for fname in ("config.json", "manifest.json", "tokenizer.model", "weights.pt"):
        shutil.copyfile(inference_dir / fname, dst_inf / fname)

    if has_coreml:
        _copy_coreml(stateless_coreml.resolve(), out_dir / "20m/coreml/ios18-int8-block32")
        _copy_coreml(kvbatch5_coreml.resolve(), out_dir / "20m/coreml/ios18-int8-block32-kvbatch-v5")

    _extract_source_snapshot(repo_root, out_dir / "source")

    eval_doc = _build_eval_doc(confirm_summary, preflight_json, inf_manifest, coreml_status)
    eval_dir = out_dir / "20m/evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)
    (eval_dir / "summary.json").write_text(
        json.dumps(eval_doc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    (out_dir / ".gitattributes").write_text(GITATTRIBUTES_TEXT, encoding="utf-8", newline="\n")
    (out_dir / "verify_release.py").write_text(VERIFY_RELEASE_PY, encoding="utf-8", newline="\n")
    (out_dir / "infer.py").write_text(INFER_PY, encoding="utf-8", newline="\n")
    (out_dir / "NOTICE.md").write_text(NOTICE_MD, encoding="utf-8", newline="\n")
    (out_dir / "README.md").write_text(
        _render_readme(coreml_status, eval_doc, inf_manifest_sha),
        encoding="utf-8",
        newline="\n",
    )

    cfg = json.loads((inference_dir / "config.json").read_text(encoding="utf-8"))
    release_doc = {
        "format": "vimeml_hf_release_v1",
        "repo_id": REPO_ID,
        "license": "gpl-3.0-or-later",
        "model_version": MODEL_VERSION,
        "desktop_models_repo": V6_REPO_URL,
        "models": {
            "20m": {
                "release_name": RELEASE_NAME,
                "arm": DEFAULT_ARM,
                "checkpoint_sha256": ckpt_sha,
                "bundle_manifest_sha256": inf_manifest_sha,
                "coreml_status": coreml_status,
                "coreml_manifest_sha256": coreml_shas,
                "runtime_contract": "kvbatch-v5 / VML2",
                "v3_state_shape": inf_manifest.get("v3_state_shape"),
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
        _render_readme("attached", eval_doc, inf_manifest_sha),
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
    parser.add_argument("--base-dir", type=Path, help="Local Voltline/vimeml-ja-v7 snapshot for --attach-coreml.")
    parser.add_argument("--inference-dir", type=Path, default=ROOT / "artifacts/releases/vimeml-ja-v7-20m/inference")
    parser.add_argument("--readings", type=Path, default=ROOT / "outputs/ja-gen-stage2/kana-index.json")
    parser.add_argument("--confirm-summary", type=Path, default=ROOT / "outputs/benchmarks/ja-v7-20m-confirmation/run-01/summary.json")
    parser.add_argument("--preflight-json", type=Path, default=ROOT / "outputs/benchmarks/ja-v7-20m-confirmation/run-01/preflight.json")
    parser.add_argument("--stateless-coreml", type=Path)
    parser.add_argument("--kvbatch5-coreml", type=Path)
    parser.add_argument("--allow-pending-coreml", action="store_true")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--allow-custom-hashes", action="store_true")
    parser.add_argument("--upload", action="store_true")
    parser.add_argument("--commit-message", default="Publish vimeml-ja-v7-20m release")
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
            preflight_json=args.preflight_json if args.preflight_json and args.preflight_json.is_file() else None,
            out_dir=args.out_dir,
            stateless_coreml=args.stateless_coreml,
            kvbatch5_coreml=args.kvbatch5_coreml,
            allow_pending_coreml=args.allow_pending_coreml,
            allow_dirty=args.allow_dirty,
            allow_custom_hashes=args.allow_custom_hashes,
            require_gate=True,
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
