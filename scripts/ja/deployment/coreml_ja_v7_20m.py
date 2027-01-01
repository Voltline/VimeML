"""vimeml-ja-v7-20m (`kvbatch-v5` / VML2) Core ML & Linux PyTorch parity driver.

Self-contained untracked deployment script built strictly on top of VimeML `main` (`b41e727`)
`vimeml.deployment.zh_v3_coreml`, `prepare_ja_v6_20m`, and `vimeml.deployment.ja_search` so that
every exported bundle converts and verifies identically on Mac with 0 tracked-file edits.

Stages:
  prepare    (Linux CUDA/CPU) export stripped FP32 bundle, Japanese FP32 reference fixtures,
             PyTorch kvbatch-v5 4-function checks (incl. B>1 state parity), 125-case development-
             only Japanese generation + AzooKey N-best 20 fixture, --torch 125/125 self-test, and
             fake-int8-b32 (in_axis & out_axis) 125-case proxy gate.
  check      (Mac) PyTorch vs bundle stateless & traced kvbatch-v5 checks.
  build      (Mac) Core ML stateless FP32 -> INT8-b32, kvbatch-v5 source -> INT8-b32 merged.
  fixture    (Mac) generic kvbatch-v5 prefix/score plumbing fixture.
  search     (Mac) 125-case Japanese constrained beam-16 + AzooKey merge & score parity check.
  measure    (Mac) same-session latency benchmark (compatible with ja-v6-20m kvbatch-v4).
  loadorder  (Mac) multifunction load-order footprint check.
  ios        (Mac) compile TinyJapaneseV7<Tag>KVBatchV5FP32KVINT8.mlmodelc + manifest.
  run-all    (Mac) run check -> build -> measure -> loadorder -> search -> fixture -> ios.

Strictly development splits only; never opens test or blind splits.
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path
import shutil
import statistics
import sys
import time
import traceback
import json

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/ja/deployment"))
sys.path.insert(0, str(ROOT / "scripts/zh/deployment"))

from prepare_ja_v6_20m import (  # noqa: E402
    BEAM,
    DEFAULT_INDEX,
    DEFAULT_KANA_POOL,
    DEFAULT_LAMBDA,
    FIXTURE_TEXT,
    READING_TABLE,
    TOKENIZER_DIR,
    TOKENIZER_SHA256,
    TOPK,
    build_generation_fixture,
    lm_score_inputs,
    select_fixture_cases,
    task_score_inputs,
)
from vimeml.benchmarks.kana_gen_ja import lm_scores_safe, merge_and_rank, task_scores  # noqa: E402
from vimeml.deployment import ja_search as js, v2, zh_v3_coreml as vc  # noqa: E402
from vimeml.deployment.bundle import environment, fresh_directory, read_json, write_json as _bundle_write_json  # noqa: E402


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    _bundle_write_json(path, value)
from vimeml.deployment.zh_torch_backend import ModelBatchBackend  # noqa: E402
from vimeml.training.data import file_sha  # noqa: E402
from vimeml.training.model_zh_v3 import clone_fake_int8_b32  # noqa: E402

RELEASE_PREFIX = "vimeml-ja-v7-20m"
EXPECTED_INDEX_SHA256 = "b60c485d7ba29aa89d375e60467f94a3567e0c48718e9df2bd7a8c9cb16bde5b"
DEFAULT_ORDERS = ("score>prefix>scored", "prefix>score", "score>scored", "scored>score")

ARMS: dict[str, tuple[str, str]] = {
    "jv7_m9_d384_s1": ("jv7_m9_d384_s1-c40", "M9D384S1"),
    "jv7_m9_d384_s2": ("jv7_m9_d384_s2-c40", "M9D384S2"),
    "jv7_m9_d384_s3": ("jv7_m9_d384_s3-c40", "M9D384S3"),
    "jv7_m9_d384_s4": ("jv7_m9_d384_s4-c40", "M9D384S4"),
    "jv7_m8_d384_s1": ("jv7_m8_d384_s1-c40", "M8D384S1"),
    "jv7_m8_d384_s3": ("jv7_m8_d384_s3-c40", "M8D384S3"),
    "jv7_m9_d384_ff1024_s1": ("jv7_m9_d384_ff1024_s1-c40", "M9FF1024S1"),
    "jv7_m9_d384_ff1024_s3": ("jv7_m9_d384_ff1024_s3-c40", "M9FF1024S3"),
}
ARM_ORDER = tuple(ARMS)


def bundle_dir(root: Path, arm: str) -> Path:
    candidates = (
        root / f"artifacts/releases/{RELEASE_PREFIX}-{arm}/inference",
        root / f"artifacts/releases/{RELEASE_PREFIX}/inference",
        root / "20m/inference",
    )
    for cand in candidates:
        if (cand / "manifest.json").is_file():
            return cand
    return candidates[0]


def reference_dir(root: Path, arm: str) -> Path:
    return root / f"outputs/deployment/{RELEASE_PREFIX}-{arm}-fp32-input"


def torch_check_file(root: Path, arm: str) -> Path:
    return root / f"outputs/deployment/ja-v7-20m-torch-check/{arm}-torch-check.json"


def gen_fixture_dir(root: Path, arm: str) -> Path:
    return root / f"outputs/vime-fixtures/ja-generation-v7-20m-{arm}-task-r1"


def parse_arms(arm_arg: str, root: Path = ROOT, allow_auto: bool = False) -> tuple[str, ...]:
    if arm_arg in ("auto", "all"):
        if allow_auto:
            found = tuple(a for a in ARM_ORDER if (bundle_dir(root, a) / "manifest.json").is_file())
            if found:
                return found
            raise SystemExit(f"No unpacked {RELEASE_PREFIX}-* bundles under {root / 'artifacts/releases'}")
        return ARM_ORDER
    items = tuple(x.strip() for x in arm_arg.split(",") if x.strip())
    unknown = [x for x in items if x not in ARMS]
    if unknown or not items:
        raise SystemExit(f"Unknown arm(s): {unknown}. Valid: {', '.join(ARM_ORDER)}, auto, all")
    return items


def fresh(path: Path) -> Path:
    path = Path(path)
    if path.exists():
        raise SystemExit(f"{path} exists; choose a new output.")
    return path


def dir_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in Path(path).rglob("*") if p.is_file())


def compile_mlmodelc(package: Path, dest: Path) -> Path:
    import subprocess

    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["xcrun", "coremlcompiler", "compile", str(Path(package) / "model.mlpackage"), str(dest)],
        check=True, capture_output=True, text=True,
    )
    compiled = dest / "model.mlmodelc"
    if not (compiled / "coremldata.bin").is_file():
        raise RuntimeError(f"Missing coremldata.bin in {compiled}")
    return compiled


def score_rows_v3(runner, rows):
    """Score (prefix_ids, continuation_ids) pairs via kvbatch-v5 `prefix` + `score`."""
    out, groups = [None] * len(rows), {}
    for i, row in enumerate(rows):
        if row is not None:
            groups.setdefault(tuple(row[0]), []).append(i)
    for prefix, idx in groups.items():
        sums, _ = vc.score_continuations(runner, list(prefix), [list(rows[i][1]) for i in idx], prefill="prefix")
        for i, value in zip(idx, sums):
            out[i] = value
    return out


def lm_rows(items):
    return [None if x is None else (x[0][:x[1]], x[0][x[1]:]) for x in items]


def generation_only(texts, gen, lm, lam):
    key = [
        (gen[i] + lam * lm[i]) if lm[i] is not None and gen[i] is not None
        else (gen[i] if gen[i] is not None else float("-inf"))
        for i in range(len(texts))
    ]
    return [texts[i] for i in sorted(range(len(texts)), key=lambda i: (-key[i], i))]


def compare_ranked(got, want):
    ref = dict(want)
    common = [abs(s - ref[t]) for t, s in got if t in ref]
    return {
        "exact": [t for t, _ in got] == [t for t, _ in want],
        "top1_equal": bool(got) and bool(want) and got[0][0] == want[0][0],
        "set_equal": {t for t, _ in got} == {t for t, _ in want},
        "max_common_score_diff": max(common or [0.0]),
    }


def max_diff(got, want):
    pairs = [(g, w) for g, w in zip(got, want) if g is not None or w is not None]
    if any((g is None) != (w is None) for g, w in pairs):
        return float("inf")
    return max([abs(g - w) for g, w in pairs] or [0.0])


def check_case_v3(c, runner, backend, sp, index, search_cfg, lam):
    reading, context = c["reading"], c["context"]
    t0 = time.perf_counter()
    ranked, stats = js.search(
        backend, sp, index, reading, context,
        beam=search_cfg["beam"], topk=search_cfg["topk"],
        search_mode=search_cfg["mode"], fallback_free=search_cfg["fallback_free"],
    )
    search_ms = (time.perf_counter() - t0) * 1000
    got = [(t, s) for t, s, _ in ranked]
    generation = compare_ranked(got, [(x["text"], x["beam_score"]) for x in c["top"]])

    merged = c["merged"]
    fixture_gen = [
        x["text"] for x in sorted((x for x in merged if x["gen_rank"] is not None), key=lambda x: x["gen_rank"])
    ]
    gen = score_rows_v3(runner, [
        None if x["gen_prompt_ids"] is None else (x["gen_prompt_ids"], x["gen_output_ids"]) for x in merged
    ])
    lm = score_rows_v3(runner, [
        None if x["lm_ids"] is None else (x["lm_ids"][:x["lm_from"]], x["lm_ids"][x["lm_from"]:]) for x in merged
    ])
    final = [g + lam * l if g is not None and l is not None else None for g, l in zip(gen, lm)]
    shown_scores = merge_and_rank(c["azookey"], fixture_gen, gen, lm, lam=lam)
    scores = {
        "max_gen_diff": max_diff(gen, [x["gen_score"] for x in merged]),
        "max_lm_diff": max_diff(lm, [x["lm_score"] for x in merged]),
        "max_final_diff": max_diff(final, [x["final_score"] for x in merged]),
        "shown_top1_equal": shown_scores[:1] == c["shown"][:1],
        "shown_exact": shown_scores == c["shown"],
    }

    t1 = time.perf_counter()
    texts = [t for t, _ in got]
    union = list(dict.fromkeys(list(c["azookey"]) + texts))
    max_ctx = runner.shape.context
    p_gen = score_rows_v3(runner, task_score_inputs(sp, reading, context, union, max_ctx))
    p_lm = score_rows_v3(runner, lm_rows(lm_score_inputs(sp, context, union, max_ctx)[0]))
    shown = merge_and_rank(c["azookey"], texts, p_gen, p_lm, lam=lam)
    at = {t: i for i, t in enumerate(union)}
    rescored = generation_only(texts, [p_gen[at[t]] for t in texts], [p_lm[at[t]] for t in texts], lam)
    score_ms = (time.perf_counter() - t1) * 1000
    pipeline = {
        "shown_top1": shown[0] if shown else None,
        "shown_top1_equal": shown[:1] == c["shown"][:1],
        "rescored_top1_equal": rescored[:1] == c["rescored"][:1],
    }
    return {
        "id": c["id"], "stratum": c.get("stratum"), "generation": generation,
        "scores": scores, "pipeline": pipeline, "search_fallback": stats.fallback,
        "top": got, "search_ms": round(search_ms, 1), "score_ms": round(score_ms, 1),
    }


def summarize_search_rows(rows: list[dict]) -> dict:
    def count(section, key):
        return sum(bool(r[section][key]) for r in rows)

    return {
        "cases": len(rows),
        "generation": {k: count("generation", k) for k in ("exact", "top1_equal", "set_equal")}
                      | {"max_common_score_diff": round(max(r["generation"]["max_common_score_diff"] for r in rows), 5)},
        "scores": {k: round(max(r["scores"][k] for r in rows), 5) for k in ("max_gen_diff", "max_lm_diff", "max_final_diff")}
                  | {k: count("scores", k) for k in ("shown_top1_equal", "shown_exact")},
        "pipeline": {k: count("pipeline", k) for k in ("shown_top1_equal", "rescored_top1_equal")},
        "search_fallbacks": sum(bool(r["search_fallback"]) for r in rows),
        "p50_search_ms": round(statistics.median(r["search_ms"] for r in rows), 1),
        "p50_score_ms": round(statistics.median(r["score_ms"] for r in rows), 1),
        "differing_cases": {
            "generation_top1": [r["id"] for r in rows if not r["generation"]["top1_equal"]],
            "scores_shown_top1": [r["id"] for r in rows if not r["scores"]["shown_top1_equal"]],
            "pipeline_shown_top1": [r["id"] for r in rows if not r["pipeline"]["shown_top1_equal"]],
            "pipeline_rescored_top1": [r["id"] for r in rows if not r["pipeline"]["rescored_top1_equal"]],
        },
    }


def run_search_cases_v3(cases_path: Path, meta: dict, runner, sp, index, ref_runner=None, limit: int = 0):
    backend = vc.BatchBackendV3(runner, scored=False)
    ref_backend = vc.BatchBackendV3(ref_runner, scored=False) if ref_runner is not None else None
    lam = meta["rescoring"]["lambda"]
    rows = []
    with open(cases_path, encoding="utf-8") as f:
        cases = [json.loads(line) for line in f if line.strip()]
    if limit:
        cases = cases[:limit]
    for c in cases:
        row = check_case_v3(c, runner, backend, sp, index, meta["search"], lam)
        if ref_backend is not None:
            r_ranked, _ = js.search(
                ref_backend, sp, index, c["reading"], c["context"],
                beam=meta["search"]["beam"], topk=meta["search"]["topk"],
                search_mode=meta["search"]["mode"], fallback_free=meta["search"]["fallback_free"],
            )
            row["generation_vs_reference"] = compare_ranked(row["top"], [(t, s) for t, s, _ in r_ranked])
        rows.append(row)
    summary = summarize_search_rows(rows)
    if ref_backend is not None:
        summary["generation_vs_reference"] = {
            k: sum(bool(r["generation_vs_reference"][k]) for r in rows)
            for k in ("exact", "top1_equal", "set_equal")
        }
    return summary, rows


def run_fake_int8_ja_cases(model, sp, index, cases_path: Path, meta: dict, device: str) -> dict:
    """Fast CUDA/CPU fake-int8-b32 (in_axis & out_axis) proxy over the 125-case Japanese fixture."""
    import torch

    with open(cases_path, encoding="utf-8") as f:
        cases = [json.loads(line) for line in f if line.strip()]
    lam = meta["rescoring"]["lambda"]
    search_cfg = meta["search"]
    results = {}
    for label, axis in (("in_axis", 1), ("out_axis", 0)):
        mq = clone_fake_int8_b32(model, block_size=32, quantize_conv=False, axis=axis).to(device).eval()
        be = ModelBatchBackend(mq, device)
        rows = []
        for c in cases:
            reading, context = c["reading"], c["context"]
            ranked, stats = js.search(
                be, sp, index, reading, context,
                beam=search_cfg["beam"], topk=search_cfg["topk"],
                search_mode=search_cfg["mode"], fallback_free=search_cfg["fallback_free"],
            )
            got = [(t, s) for t, s, _ in ranked]
            generation = compare_ranked(got, [(x["text"], x["beam_score"]) for x in c["top"]])

            merged = c["merged"]
            union_ref = [x["text"] for x in merged]
            fixture_gen = [
                x["text"] for x in sorted((x for x in merged if x["gen_rank"] is not None), key=lambda x: x["gen_rank"])
            ]
            gen_ref = task_scores(mq, sp, reading, context, union_ref, device=device) if union_ref else []
            lm_ref = lm_scores_safe(mq, sp, context, union_ref, device=device) if union_ref else []
            final_ref = [
                g + lam * l if g is not None and l is not None else None for g, l in zip(gen_ref, lm_ref)
            ]
            shown_scores = merge_and_rank(c["azookey"], fixture_gen, gen_ref, lm_ref, lam=lam)
            scores = {
                "max_gen_diff": max_diff(gen_ref, [x["gen_score"] for x in merged]),
                "max_lm_diff": max_diff(lm_ref, [x["lm_score"] for x in merged]),
                "max_final_diff": max_diff(final_ref, [x["final_score"] for x in merged]),
                "shown_top1_equal": shown_scores[:1] == c["shown"][:1],
                "shown_exact": shown_scores == c["shown"],
            }

            texts = [t for t, _ in got]
            union = list(dict.fromkeys(list(c["azookey"]) + texts))
            p_gen = task_scores(mq, sp, reading, context, union, device=device) if union else []
            p_lm = lm_scores_safe(mq, sp, context, union, device=device) if union else []
            shown = merge_and_rank(c["azookey"], texts, p_gen, p_lm, lam=lam)
            at = {t: i for i, t in enumerate(union)}
            rescored = generation_only(texts, [p_gen[at[t]] for t in texts], [p_lm[at[t]] for t in texts], lam)
            rows.append({
                "id": c["id"], "stratum": c.get("stratum"), "generation": generation,
                "scores": scores, "pipeline": {
                    "shown_top1": shown[0] if shown else None,
                    "shown_top1_equal": shown[:1] == c["shown"][:1],
                    "rescored_top1_equal": rescored[:1] == c["rescored"][:1],
                },
                "search_fallback": stats.fallback, "search_ms": 0.0, "score_ms": 0.0,
            })
        results[label] = summarize_search_rows(rows)
        del mq
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
    return results


# ---- Linux / server prepare stage -----------------------------------------------------------------

def prepare_one_arm(
    arm: str,
    *,
    root: Path,
    checkpoint: Path | None = None,
    device: str = "cuda",
    num_threads: int = 4,
    torch_search_limit: int = 0,
    tokenizer_dir: Path | None = None,
    index_path: Path | None = None,
    kana_pool: Path | None = None,
    table_path: Path | None = None,
    expected_tok_sha: str | None = TOKENIZER_SHA256,
    expected_idx_sha: str | None = EXPECTED_INDEX_SHA256,
    fixture_cases_override: list[dict] | None = None,
    fixture_text: str = FIXTURE_TEXT,
    lam: float = DEFAULT_LAMBDA,
) -> dict:
    import torch

    torch.set_num_threads(num_threads)
    if checkpoint is None:
        ckpt_dir, _ = ARMS[arm]
        checkpoint = root / f"artifacts/models/{ckpt_dir}/final.pt"
    tok_dir = tokenizer_dir or (root / TOKENIZER_DIR)
    idx_path = index_path or (root / DEFAULT_INDEX)
    kpool = kana_pool or (root / DEFAULT_KANA_POOL)
    tbl_path = table_path or (root / READING_TABLE)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint}")
    if expected_tok_sha and file_sha(tok_dir / "tokenizer.model") != expected_tok_sha:
        raise ValueError(f"Tokenizer SHA256 mismatch at {tok_dir / 'tokenizer.model'}")
    if expected_idx_sha and file_sha(idx_path) != expected_idx_sha:
        raise ValueError(f"Kana index SHA256 mismatch at {idx_path}")

    bdir = bundle_dir(root, arm)
    rdir = reference_dir(root, arm)
    fdir = gen_fixture_dir(root, arm)
    tchk = torch_check_file(root, arm)
    release_name = f"{RELEASE_PREFIX}-{arm}"

    if bdir.exists() and not (bdir / "manifest.json").is_file():
        shutil.rmtree(bdir)
    if rdir.exists() and not (rdir / "reference.json").is_file():
        shutil.rmtree(rdir)
    if fdir.exists() and not ((fdir / "cases.jsonl").is_file() and (fdir / "meta.json").is_file()):
        shutil.rmtree(fdir)

    manifest = vc.export_bundle(checkpoint, tok_dir, bdir, release_name, arm) if not bdir.exists() else vc.verify_bundle(bdir)
    ref_info = vc.prepare_reference(bdir, rdir, text=fixture_text) if not rdir.exists() else read_json(rdir / "reference.json")

    lm = vc.BundleLMZhV3(bdir)
    model_cpu = lm.model.float().eval()
    reference = vc.TorchReference(model_cpu)
    vc.trace_stateless(model_cpu)
    traced = {f: vc.trace_kv(model_cpu, f) for f in vc.FUNCTIONS}
    checks = {
        "eager_fp32kv": vc.run_checks(reference, vc.TorchRunnerV3(model_cpu, "fp32"), vc.FUNCTIONS, "fp32kv", strict=True),
        "traced_fp32kv": vc.run_checks(reference, vc.TorchRunnerV3(model_cpu, "fp32", traced), vc.FUNCTIONS, "fp32kv", strict=True),
        "eager_fp16kv": vc.run_checks(reference, vc.TorchRunnerV3(model_cpu, "fp16"), vc.FUNCTIONS, "fp16kv", strict=False),
    }
    failed = [k for k in ("eager_fp32kv", "traced_fp32kv") if any(c["rows_outside_tolerance"] for c in checks[k])]
    if failed:
        raise AssertionError(f"{arm} failed PyTorch fp32kv check: {failed}")
    fp16kv_ok = not any(c["rows_outside_tolerance"] for c in checks["eager_fp16kv"])

    index = js.KanaIndex.load(idx_path)
    cases_path = fdir / "cases.jsonl"
    if not cases_path.is_file():
        cases = fixture_cases_override if fixture_cases_override is not None else select_fixture_cases(kpool)
        model_dev = copy.deepcopy(model_cpu).to(device).eval()
        meta = build_generation_fixture(
            model_dev, lm.processor, index, cases, fdir,
            release_name=release_name,
            checkpoint_sha256=lm.metadata["checkpoint_sha256"],
            bundle_manifest_sha256=lm.metadata["bundle_manifest_sha256"],
            tokenizer_sha256=lm.metadata["tokenizer_sha256"],
            index_sha256=file_sha(idx_path),
            reading_table_sha256=file_sha(tbl_path),
            phase=f"vimeml-ja-v7-20m Wave 1 ({arm}): pure fused-MQA kvbatch-v5",
            lam=lam,
            device=device,
        )
        del model_dev
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
    else:
        meta = read_json(fdir / "meta.json")

    torch_search_summary, _ = run_search_cases_v3(
        cases_path, meta, vc.TorchRunnerV3(model_cpu, "fp32", traced),
        lm.processor, index, limit=torch_search_limit,
    )
    expected_n = torch_search_summary["cases"]
    torch_search_ok = (
        torch_search_summary["generation"]["top1_equal"] == expected_n
        and torch_search_summary["scores"]["shown_top1_equal"] == expected_n
        and torch_search_summary["pipeline"]["shown_top1_equal"] == expected_n
    )
    if not torch_search_ok:
        raise AssertionError(f"{arm} failed --torch kvbatch-v5 search self-test: {torch_search_summary}")

    fake_int8 = run_fake_int8_ja_cases(model_cpu, lm.processor, index, cases_path, meta, device)
    payload = {
        "format": "vimeml_ja_v7_torch_check_v1",
        "arm": arm,
        "release_name": release_name,
        "passed": True,
        "fp16kv_within_1e2": fp16kv_ok,
        "parameter_count": manifest["parameter_count"],
        "v3_state_shape": manifest["v3_state_shape"],
        "kv_step_max_abs": ref_info["kv_steps"]["max_abs_vs_stateless"],
        "native_decode_state_max_abs": ref_info["kv_steps"]["native_decode_state_max_abs"],
        "worst_by_mode": {k: max(c["max_abs"] for c in v) for k, v in checks.items()},
        "torch_search_self_test": torch_search_summary,
        "fake_int8_b32": fake_int8,
        **checks,
        "environment": environment(),
    }
    write_json(tchk, payload)
    print(
        f"[prepare] {arm}: passed kv_max={payload['worst_by_mode']['traced_fp32kv']:.3g} "
        f"torch_search={torch_search_summary['pipeline']['shown_top1_equal']}/{expected_n} "
        f"fake_int8_in={fake_int8['in_axis']['pipeline']['shown_top1_equal']}/{fake_int8['in_axis']['cases']} "
        f"fake_int8_out={fake_int8['out_axis']['pipeline']['shown_top1_equal']}/{fake_int8['out_axis']['cases']}",
        flush=True,
    )
    return payload


def stage_prepare(a):
    out_root = Path(a.out_root).resolve()
    arms = parse_arms(a.arm, out_root, allow_auto=False)
    summary = {}
    for arm in arms:
        ckpt = Path(a.checkpoint) if (a.checkpoint and len(arms) == 1) else None
        payload = prepare_one_arm(
            arm, root=out_root, checkpoint=ckpt, device=a.device,
            num_threads=a.num_threads, torch_search_limit=a.torch_search_limit,
        )
        summary[arm] = {
            "passed": payload["passed"],
            "params": payload["parameter_count"],
            "worst": payload["worst_by_mode"],
            "torch_search_pipeline": payload["torch_search_self_test"]["pipeline"]["shown_top1_equal"],
            "fake_int8_in_pipeline": payload["fake_int8_b32"]["in_axis"]["pipeline"]["shown_top1_equal"],
            "fake_int8_out_pipeline": payload["fake_int8_b32"]["out_axis"]["pipeline"]["shown_top1_equal"],
        }
    write_json(out_root / "outputs/deployment/ja-v7-20m-torch-check/summary.json", {
        "arms": summary, "all_passed": all(v["passed"] for v in summary.values()),
    })


# ---- Mac stages -----------------------------------------------------------------------------------

def run_check_arm(arm: str, out_path: Path) -> dict:
    import torch

    torch.set_num_threads(4)
    lm = vc.BundleLMZhV3(bundle_dir(ROOT, arm))
    info, arrays = vc.read_reference(reference_dir(ROOT, arm), lm)
    model = lm.model.float().eval()
    st_errors = []
    with torch.inference_mode():
        for name, case in info["cases"].items():
            actual = model(torch.from_numpy(arrays[name + "_input_ids"].copy()).long()).numpy()
            valid = case["valid_prefix"]
            st_errors.append({"case": name, **vc.error_distribution(arrays[name + "_logits"][:, :valid], actual[:, :valid])})
    vc.trace_stateless(model)
    traced = {f: vc.trace_kv(model, f) for f in vc.FUNCTIONS}
    kv_checks = vc.run_checks(vc.TorchReference(model), vc.TorchRunnerV3(model, "fp32", traced), vc.FUNCTIONS, "fp32kv", strict=True)
    passed = all(e["outside_tolerance"] == 0 for e in st_errors) and all(c["rows_outside_tolerance"] == 0 for c in kv_checks)
    payload = {
        "arm": arm, "passed": passed, "v3_state_shape": lm.shape.to_dict(),
        "stateless_max_abs": max(e["max_abs"] for e in st_errors),
        "traced_kv_max_abs": max(c["max_abs"] for c in kv_checks),
        "stateless": st_errors, "kv_checks": kv_checks, "environment": environment(),
    }
    write_json(out_path, payload)
    print(f"[check] {arm}: passed={passed} st_max={payload['stateless_max_abs']:.3g} kv_max={payload['traced_kv_max_abs']:.3g}", flush=True)
    return payload


def stage_check(a):
    out_dir = fresh(Path(a.output_dir))
    out_dir.mkdir(parents=True)
    results = {arm: run_check_arm(arm, out_dir / f"{arm}.json") for arm in parse_arms(a.arm, allow_auto=True)}
    write_json(out_dir / "summary.json", {"arms": results, "passed": all(r["passed"] for r in results.values())})


def run_build_arm(arm: str, variant: str, arm_dir: Path) -> dict:
    bdir = bundle_dir(ROOT, arm)
    rdir = reference_dir(ROOT, arm)
    arm_dir.mkdir(parents=True, exist_ok=True)
    record = {"arm": arm, "variant": variant, "status": "ok"}
    try:
        st_fp32 = arm_dir / "stateless-fp32"
        st_align = arm_dir / "stateless-align-fp32"
        st_int8 = arm_dir / "stateless-int8"
        vc.convert_stateless(bdir, st_fp32)
        align_st = vc.align_stateless(bdir, st_fp32, rdir, st_align)
        record["stateless_fp32_align"] = {"passed": align_st["passed"], "max_abs": align_st["summary"]["max_abs"]}
        if not align_st["passed"]:
            raise RuntimeError(f"Stateless FP32 alignment failed (max={align_st['summary']['max_abs']})")
        vc.compress_stateless(st_fp32, st_int8, st_align / "alignment.json")
        st_int8_man = read_json(st_int8 / "manifest.json")
        record["stateless_int8_bytes"] = {
            "package": st_int8_man["package_bytes"],
            "weights_bin": st_int8_man["weight_bin_bytes"],
            "excluded_fp32_constants": len(st_int8_man["compression"]["excluded_constants"]),
        }

        kv_dir = arm_dir / f"kv-{variant}"
        kv_dir.mkdir()
        for fn in vc.FUNCTIONS:
            vc.convert_kv(bdir, kv_dir / f"src-{fn}", fn, variant)
        vc.merge_kv({fn: kv_dir / f"src-{fn}" for fn in vc.FUNCTIONS}, kv_dir / "src-merged")
        src_man = read_json(kv_dir / "src-merged/manifest.json")
        src_align = vc.align_kv(kv_dir / "src-merged", bdir, kv_dir / "src-merged-align")
        record["kv_src_align"] = {
            "passed": src_align["passed"],
            "max_abs": max(c["max_abs"] for c in src_align["checks"]),
            "package_bytes": src_man["package_bytes"],
            "weight_bin_bytes": src_man["weight_bin_bytes"],
        }
        if not src_align["passed"]:
            raise RuntimeError(f"KV v5 source alignment failed (max={record['kv_src_align']['max_abs']})")

        for fn in vc.FUNCTIONS:
            vc.compress_kv(kv_dir / f"src-{fn}", kv_dir / f"int8-{fn}", kv_dir / "src-merged-align/alignment.json")
        vc.merge_kv({fn: kv_dir / f"int8-{fn}" for fn in vc.FUNCTIONS}, kv_dir / "int8-merged")
        int8_man = read_json(kv_dir / "int8-merged/manifest.json")
        int8_align = vc.align_kv(kv_dir / "int8-merged", bdir, kv_dir / "int8-merged-align", stateless=st_int8)

        compiled = compile_mlmodelc(kv_dir / "int8-merged", arm_dir / "_compiled_tmp")
        compiled_bytes = dir_bytes(compiled)
        shutil.rmtree(arm_dir / "_compiled_tmp")
        record["v3_state_shape"] = int8_man["v3_state_shape"]
        record["kv_int8_align"] = {
            "passed": int8_align["passed"],
            "max_abs": max(c["max_abs"] for c in int8_align["checks"]),
            "package_bytes": int8_man["package_bytes"],
            "weight_bin_bytes": int8_man["weight_bin_bytes"],
            "compiled_mlmodelc_bytes": compiled_bytes,
        }
    except Exception as exc:
        record["status"] = "failed"
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["traceback"] = traceback.format_exc()
        print(f"[build] {arm} FAILED: {record['error']}", flush=True)
    write_json(arm_dir / "build-summary.json", record)
    print(f"[build] {arm} ({record['status']}): {json.dumps(record.get('kv_int8_align', {}), ensure_ascii=False)}", flush=True)
    return record


def stage_build(a):
    out_dir = fresh(Path(a.output_dir))
    out_dir.mkdir(parents=True)
    results = {arm: run_build_arm(arm, a.variant, out_dir / arm) for arm in parse_arms(a.arm, allow_auto=True)}
    write_json(out_dir / "build-summary.json", results)


def run_search_arm(arm: str, package: Path, out_dir: Path, reference: Path | None = None, use_torch: bool = False) -> dict:
    lm = vc.BundleLMZhV3(bundle_dir(ROOT, arm))
    fdir = gen_fixture_dir(ROOT, arm)
    cases_path = fdir / "cases.jsonl"
    meta = read_json(fdir / "meta.json")
    if meta["model"]["bundle_manifest_sha256"] != lm.metadata["bundle_manifest_sha256"]:
        raise SystemExit("Fixture was built from another bundle")
    idx_path = ROOT / DEFAULT_INDEX
    if meta["kana_index_sha256"] != file_sha(idx_path):
        raise SystemExit("Kana index differs from the fixture's")
    index = js.KanaIndex.load(idx_path)
    runner = vc.TorchRunnerV3(lm.model.float().eval(), "fp32") if use_torch else vc.CoreMLRunnerV3(package, functions=("logits", "prefix", "score"))
    ref_runner = vc.CoreMLRunnerV3(reference, functions=("logits", "prefix", "score")) if reference else None
    summary, rows = run_search_cases_v3(cases_path, meta, runner, lm.processor, index, ref_runner)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "summary.json", {
        "format": "vimeml_kv_batch_v5_search_check_ja",
        "arm": arm,
        "package": "pytorch-fp32 (self-test)" if use_torch else str(package),
        "package_manifest_sha256": None if use_torch else file_sha(Path(package) / "manifest.json"),
        "reference": str(reference) if reference else None,
        "fixture": str(cases_path),
        "summary": summary,
        "environment": environment(),
    })
    with open(out_dir / "cases.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[search] {arm}: {json.dumps(summary, ensure_ascii=False)}", flush=True)
    return summary


def stage_search(a):
    out_dir = fresh(Path(a.output_dir))
    results = {}
    for arm in parse_arms(a.arm, allow_auto=True):
        pkg = Path(a.build_dir) / arm / f"kv-{a.variant}/int8-merged"
        ref = Path(a.build_dir) / arm / f"kv-{a.variant}/src-merged" if a.with_reference else None
        results[arm] = run_search_arm(arm, pkg, out_dir / arm, ref, use_torch=a.torch)
    write_json(out_dir / "summary.json", results)


def run_fixture_arm_ja(arm: str, package: Path, stateless: Path, out_dir: Path) -> dict:
    import coreml_zh_v3 as cz3

    orig_bundle_dir = cz3.bundle_dir
    cz3.bundle_dir = bundle_dir
    try:
        return cz3.run_fixture_arm(arm, package, stateless, out_dir)
    finally:
        cz3.bundle_dir = orig_bundle_dir


def stage_fixture(a):
    out = fresh(Path(a.output_dir))
    results = {}
    for arm in parse_arms(a.arm, allow_auto=True):
        arm_root = Path(a.build_dir) / arm
        results[arm] = run_fixture_arm_ja(arm, arm_root / f"kv-{a.variant}/int8-merged", arm_root / "stateless-int8", out / arm)
    write_json(out / "summary.json", results)


def stage_measure(a):
    import coreml_zh_v3 as cz3

    pkgs = [(p.partition("=")[0], Path(p.partition("=")[2])) for p in a.packages]
    cz3.measure_packages(pkgs, fresh(Path(a.output)), a.prompt, a.own, a.score_tokens, a.repeats, a.warmup)


def stage_loadorder(a):
    import coreml_zh_v3 as cz3

    pkgs = [(p.partition("=")[0], Path(p.partition("=")[2])) for p in a.packages]
    cz3.run_loadorder(pkgs, fresh(Path(a.output)), Path(a.compiled), a.orders, a.prompt, a.steps, a.score_tokens, a.rounds, a.runs)


def run_ios_arm(arm: str, package: Path, alignment: Path, search_dir: Path, fixture_dir: Path, out_dir: Path) -> dict:
    manifest = vc.verify_merged_kv(package)
    pkg_sha = file_sha(package / "manifest.json")
    gate = read_json(alignment)
    if gate.get("format") != vc.KV_ALIGNMENT_FORMAT or not gate.get("passed") or gate["coreml_manifest_sha256"] != pkg_sha:
        raise ValueError(f"{arm}: passed INT8 kvbatch-v5 alignment required before iOS packaging")
    variant = manifest["variant"]["name"]
    _, tag = ARMS[arm]
    resource = f"TinyJapaneseV7{tag}KVBatchV5{variant.replace('-', '').upper()}INT8.mlmodelc"
    fresh_directory(out_dir)
    resources = out_dir / "Resources"
    resources.mkdir()
    compiled = compile_mlmodelc(package, out_dir / "_compile")
    shutil.copytree(compiled, resources / resource)
    shutil.rmtree(out_dir / "_compile")
    for fname in ("prefix.jsonl", "score.jsonl", "meta.json"):
        shutil.copyfile(fixture_dir / fname, out_dir / f"KVBatchV5Fixture-ja-v7-{arm}-{variant}-{fname}")
    b = manifest["bundle"]
    section = {
        "arm": arm, "resource": resource, "variant": manifest["variant"],
        "source_manifest_sha256": pkg_sha,
        "compiled_bytes": dir_bytes(resources / resource),
        "compiled_files_sha256": {n: e["sha256"] for n, e in v2.inventory(resources / resource, hashes=True).items()},
        "v3_state_shape": manifest["v3_state_shape"],
        "functions": manifest["functions"], "loading": manifest["loading"],
        "alignment_tolerance": gate["tolerance"], "alignment_sha256": file_sha(alignment),
        "search_check": read_json(search_dir / "summary.json")["summary"],
    }
    write_json(resources / "VimeLMManifestJaV7KVBatchV5-fp32kv.json", {
        "format": "vime_ios_lm_ja_v7_kv_batch_v5",
        "bundle_manifest_sha256": b["bundle_manifest_sha256"],
        "tokenizer_sha256": b["tokenizer_sha256"],
        "kv_batch_v5": section,
    })
    write_json(out_dir / "manifest.json", {
        "format": "vimeml_ja_v7_ios_resources_v1",
        "arm": arm, "resource": resource, "compiled_bytes": section["compiled_bytes"],
        "files": v2.inventory(out_dir),
    })
    print(f"[ios] {arm}: {resource} ({section['compiled_bytes']:,} bytes)", flush=True)
    return section


def stage_ios(a):
    out = fresh(Path(a.output_dir))
    results = {}
    for arm in parse_arms(a.arm, allow_auto=True):
        arm_root = Path(a.build_dir) / arm
        results[arm] = run_ios_arm(
            arm, arm_root / f"kv-{a.variant}/int8-merged",
            arm_root / f"kv-{a.variant}/int8-merged-align/alignment.json",
            Path(a.search_dir) / arm, Path(a.fixture_dir) / arm, out / arm,
        )
    write_json(out / "summary.json", results)


def stage_run_all(a):
    import coreml_zh_v3 as cz3

    out = fresh(Path(a.output_dir))
    out.mkdir(parents=True)
    arms = parse_arms(a.arm, allow_auto=True)
    check_res = {arm: run_check_arm(arm, out / "check" / f"{arm}.json") for arm in arms}
    write_json(out / "check/summary.json", check_res)
    build_res = {arm: run_build_arm(arm, a.variant, out / "build" / arm) for arm in arms}
    write_json(out / "build/summary.json", build_res)
    built_pkgs = [
        (arm, out / "build" / arm / f"kv-{a.variant}/int8-merged")
        for arm in arms if build_res[arm]["status"] == "ok" and build_res[arm]["kv_int8_align"]["passed"]
    ]
    all_pkgs = list(built_pkgs)
    if a.v6_package and Path(a.v6_package).is_dir():
        all_pkgs.insert(0, ("ja_v6_20m", Path(a.v6_package)))
    lat48 = cz3.measure_packages(all_pkgs, out / "latency-p48.json", prompt=48) if all_pkgs else []
    lat80 = cz3.measure_packages(all_pkgs, out / "latency-p80.json", prompt=80) if all_pkgs else []
    load_res = cz3.run_loadorder(all_pkgs, out / "loadorder.json", out / "_compiled-mem") if all_pkgs else {}
    if (out / "_compiled-mem").exists():
        shutil.rmtree(out / "_compiled-mem")
    search_res, fixture_res, ios_res = {}, {}, {}
    for arm, pkg in built_pkgs:
        arm_build = out / "build" / arm
        search_res[arm] = run_search_arm(arm, pkg, out / "search" / arm, arm_build / f"kv-{a.variant}/src-merged")
        fixture_res[arm] = run_fixture_arm_ja(arm, pkg, arm_build / "stateless-int8", out / "fixture" / arm)
        ios_res[arm] = run_ios_arm(
            arm, pkg, arm_build / f"kv-{a.variant}/int8-merged-align/alignment.json",
            out / "search" / arm, out / "fixture" / arm, out / "ios" / arm,
        )
    write_json(out / "summary.json", {
        "format": "vimeml_ja_v7_mac_run_all_v1", "variant": a.variant, "arms": list(arms),
        "check": {k: v["passed"] for k, v in check_res.items()}, "build": build_res,
        "latency_p48": lat48, "latency_p80": lat80,
        "loadorder_summary": {k: v["median_mib"] for k, v in load_res.items()},
        "search": search_res, "fixture": fixture_res,
        "ios": {k: {"resource": v["resource"], "compiled_bytes": v["compiled_bytes"],
                    "v3_state_shape": v["v3_state_shape"]} for k, v in ios_res.items()},
        "environment": environment(),
    })
    print(f"[DONE] Mac ja-v7 run-all complete -> {out / 'summary.json'}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="stage", required=True)

    s = sub.add_parser("prepare")
    s.add_argument("--arm", default="all")
    s.add_argument("--out-root", default=str(ROOT))
    s.add_argument("--checkpoint", default=None)
    s.add_argument("--device", default="cuda")
    s.add_argument("--num-threads", type=int, default=4)
    s.add_argument("--torch-search-limit", type=int, default=0)

    s = sub.add_parser("check")
    s.add_argument("--arm", default="auto")
    s.add_argument("--output-dir", default=str(ROOT / "outputs/deployment/ja-v7-20m-mac-check"))

    s = sub.add_parser("build")
    s.add_argument("--arm", default="auto")
    s.add_argument("--variant", default="fp32kv", choices=list(vc.VARIANTS))
    s.add_argument("--output-dir", default=str(ROOT / "outputs/deployment/ja-v7-20m-mac-build"))

    s = sub.add_parser("search")
    s.add_argument("--arm", default="auto")
    s.add_argument("--variant", default="fp32kv", choices=list(vc.VARIANTS))
    s.add_argument("--build-dir", default=str(ROOT / "outputs/deployment/ja-v7-20m-mac-build"))
    s.add_argument("--output-dir", default=str(ROOT / "outputs/deployment/ja-v7-20m-mac-search"))
    s.add_argument("--with-reference", action="store_true")
    s.add_argument("--torch", action="store_true")

    s = sub.add_parser("fixture")
    s.add_argument("--arm", default="auto")
    s.add_argument("--variant", default="fp32kv", choices=list(vc.VARIANTS))
    s.add_argument("--build-dir", default=str(ROOT / "outputs/deployment/ja-v7-20m-mac-build"))
    s.add_argument("--output-dir", default=str(ROOT / "outputs/deployment/ja-v7-20m-mac-fixture"))

    s = sub.add_parser("measure")
    s.add_argument("output")
    s.add_argument("packages", nargs="+")
    s.add_argument("--prompt", type=int, default=48)
    s.add_argument("--own", type=int, default=16)
    s.add_argument("--score-tokens", type=int, default=16)
    s.add_argument("--repeats", type=int, default=100)
    s.add_argument("--warmup", type=int, default=10)

    s = sub.add_parser("loadorder")
    s.add_argument("output")
    s.add_argument("packages", nargs="+")
    s.add_argument("--orders", nargs="+", default=list(DEFAULT_ORDERS))
    s.add_argument("--prompt", type=int, default=48)
    s.add_argument("--steps", type=int, default=16)
    s.add_argument("--score-tokens", type=int, default=16)
    s.add_argument("--rounds", type=int, default=10)
    s.add_argument("--runs", type=int, default=3)
    s.add_argument("--compiled", default=str(ROOT / "outputs/deployment/ja-v7-20m-compiled-mem"))

    s = sub.add_parser("ios")
    s.add_argument("--arm", default="auto")
    s.add_argument("--variant", default="fp32kv", choices=list(vc.VARIANTS))
    s.add_argument("--build-dir", default=str(ROOT / "outputs/deployment/ja-v7-20m-mac-build"))
    s.add_argument("--search-dir", default=str(ROOT / "outputs/deployment/ja-v7-20m-mac-search"))
    s.add_argument("--fixture-dir", default=str(ROOT / "outputs/deployment/ja-v7-20m-mac-fixture"))
    s.add_argument("--output-dir", default=str(ROOT / "outputs/deployment/ja-v7-20m-mac-ios"))

    s = sub.add_parser("run-all")
    s.add_argument("--arm", default="auto")
    s.add_argument("--variant", default="fp32kv", choices=list(vc.VARIANTS))
    s.add_argument("--output-dir", default=str(ROOT / "outputs/deployment/ja-v7-20m-mac"))
    s.add_argument("--v6-package", help="Optional existing ja-v6-20m kvbatch-v4 int8-merged package for side-by-side latency/memory")

    a = p.parse_args()
    {
        "prepare": stage_prepare, "check": stage_check, "build": stage_build,
        "search": stage_search, "fixture": stage_fixture, "measure": stage_measure,
        "loadorder": stage_loadorder, "ios": stage_ios, "run-all": stage_run_all,
    }[a.stage](a)


if __name__ == "__main__":
    main()
