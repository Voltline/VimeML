"""vimeml-zh-v3-20m (`kvbatch-v5`) Core ML & iOS deployment driver.

Supports the 4 Wave-3 production candidates selected for Mac & iPhone 13 Pro verification:
  fast12_all_s1  12L (4 conv + 8 attn, 8 KV), qkv_conv=3, MTP-trained -> deployed
  fast12_hyb_s2  12L (4 conv + 8 attn, 8 KV), no qkv_conv
  all16_s2       16L (6 conv + 10 attn, 10 KV), qkv_conv=3, MTP-trained -> deployed
  kv8_l16_s1     16L (6 conv + 10 attn, 8 KV via kv_sources), no qkv_conv

Stages: prepare, check, build, measure, loadorder, search, fixture, incremental, ios, run-all.
Reads development split only; never modifies tracked files.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/zh/deployment"))

from vimeml.deployment import v2, zh_search as zs, zh_v3_coreml as vc  # noqa: E402
from vimeml.deployment.bundle import environment, fresh_directory, read_json, write_json as _bundle_write_json  # noqa: E402
from vimeml.training.data import file_sha  # noqa: E402


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    _bundle_write_json(path, value)


ARMS: dict[str, tuple[str, str]] = {
    "fast12_all_s1": ("v3-w3_fast12_all_s1-inc", "Fast12AllS1"),
    "fast12_hyb_s2": ("v3-w3_fast12_hyb_s2-inc", "Fast12HybS2"),
    "all16_s2": ("v3-w3_all16_s2-inc", "All16S2"),
    "kv8_l16_s1": ("v3-w3_kv8_l16_s1-inc", "KV8L16S1"),
    "w5_m8_d320_s1": ("v3-w5_m8_d320_s1-inc", "W5M8D320S1"),
    "w5_m7_d320_s2": ("v3-w5_m7_d320_s2-inc", "W5M7D320S2"),
    "w5_m6_d320_s1": ("v3-w5_m6_d320_s1-inc", "W5M6D320S1"),
    "w5_m7_rope_s1": ("v3-w5_m7_rope_s1-inc", "W5M7RopeS1"),
    "w6_m8_d320_w_s1": ("v3-w6_m8_d320_w_s1-inc", "W6M8D320WS1"),
    "w6_m8_d320_w_s2": ("v3-w6_m8_d320_w_s2-inc", "W6M8D320WS2"),
    "w6_m9_d320_s1": ("v3-w6_m9_d320_s1-inc", "W6M9D320S1"),
    "w6_m9_d320_s2": ("v3-w6_m9_d320_s2-inc", "W6M9D320S2"),
    "w6_m10_d320_s1": ("v3-w6_m10_d320_s1-inc", "W6M10D320S1"),
    "w6_m8_d384_s1": ("v3-w6_m8_d384_s1-inc", "W6M8D384S1"),
    "w6_m9_d384_s1": ("v3-w6_m9_d384_s1-inc", "W6M9D384S1"),
    "w6_m9_d384_s2": ("v3-w6_m9_d384_s2-inc", "W6M9D384S2"),
}
ARM_ORDER = tuple(ARMS)
TOKENIZER_DIR = "artifacts/tokenizers/zh-v13/zh-unigram-12288"
READINGS = "outputs/zh-readings/dict/vime_pinyin.dict.yaml"
DEFAULT_ORDERS = ("score>prefix>scored", "prefix>score", "score>scored", "scored>score")
LAMBDA = 1.6
BEAM = 16
TOPK = 10
MODE = "task"
VOCAB = 12288


def bundle_dir(root: Path, arm: str) -> Path:
    return root / f"artifacts/releases/{vc.RELEASE_PREFIX}-{arm}/inference"


def reference_dir(root: Path, arm: str) -> Path:
    return root / f"outputs/deployment/{vc.RELEASE_PREFIX}-{arm}-fp32-input"


def torch_check_file(root: Path, arm: str) -> Path:
    return root / f"outputs/deployment/zh-v3-20m-torch-check/{arm}-torch-check.json"


def gen_fixture_dir(root: Path, arm: str) -> Path:
    return root / f"outputs/vime-fixtures/zh-generation-v3-20m-{arm}-task-r1"


def inc_fixture_dir(root: Path, arm: str) -> Path:
    return root / f"outputs/vime-fixtures/zh-incremental-v3-20m-{arm}"


def parse_arms(arm_arg: str, root: Path = ROOT, allow_auto: bool = False) -> tuple[str, ...]:
    if arm_arg in ("auto", "all"):
        if allow_auto:
            found = tuple(a for a in ARM_ORDER if (bundle_dir(root, a) / "manifest.json").is_file())
            if found:
                return found
            raise SystemExit(f"No unpacked {vc.RELEASE_PREFIX}-* inference bundles found under {root / 'artifacts/releases'}")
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


# ---- Linux / server safe prepare -------------------------------------------------------------------

def stage_prepare(a):
    import torch

    torch.set_num_threads(4)
    out_root = Path(a.out_root).resolve()
    tok_dir = ROOT / TOKENIZER_DIR
    arms = parse_arms(a.arm, allow_auto=False)
    summary = {}
    for arm in arms:
        ckpt_dir, _ = ARMS[arm]
        ckpt = ROOT / f"artifacts/models/{ckpt_dir}/final.pt"
        if not ckpt.is_file():
            raise FileNotFoundError(f"Missing checkpoint: {ckpt}")
        bdir = bundle_dir(out_root, arm)
        rdir = reference_dir(out_root, arm)
        tchk = torch_check_file(out_root, arm)
        manifest = vc.export_bundle(ckpt, tok_dir, bdir, f"{vc.RELEASE_PREFIX}-{arm}", arm) if not bdir.exists() else vc.verify_bundle(bdir)
        ref_info = vc.prepare_reference(bdir, rdir) if not rdir.exists() else read_json(rdir / "reference.json")

        lm = vc.BundleLMZhV3(bdir)
        model = lm.model.float().eval()
        reference = vc.TorchReference(model)
        vc.trace_stateless(model)
        traced = {f: vc.trace_kv(model, f) for f in vc.FUNCTIONS}
        checks = {
            "eager_fp32kv": vc.run_checks(reference, vc.TorchRunnerV3(model, "fp32"), vc.FUNCTIONS, "fp32kv", strict=True),
            "traced_fp32kv": vc.run_checks(reference, vc.TorchRunnerV3(model, "fp32", traced), vc.FUNCTIONS, "fp32kv", strict=True),
            "eager_fp16kv": vc.run_checks(reference, vc.TorchRunnerV3(model, "fp16"), vc.FUNCTIONS, "fp16kv", strict=False),
        }
        failed = [k for k in ("eager_fp32kv", "traced_fp32kv") if any(c["rows_outside_tolerance"] for c in checks[k])]
        if failed:
            raise AssertionError(f"{arm} failed PyTorch fp32kv check: {failed}")
        fp16kv_ok = not any(c["rows_outside_tolerance"] for c in checks["eager_fp16kv"])
        write_json(tchk, {
            "format": "vimeml_zh_v3_torch_check_v1",
            "arm": arm,
            "passed": True,
            "fp16kv_within_1e2": fp16kv_ok,
            "parameter_count": manifest["parameter_count"],
            "v3_state_shape": manifest["v3_state_shape"],
            "kv_step_max_abs": ref_info["kv_steps"]["max_abs_vs_stateless"],
            "native_decode_state_max_abs": ref_info["kv_steps"]["native_decode_state_max_abs"],
            "worst_by_mode": {k: max(c["max_abs"] for c in v) for k, v in checks.items()},
            **checks,
            "environment": environment(),
        })
        summary[arm] = {
            "passed": True,
            "fp16kv_within_1e2": fp16kv_ok,
            "params": manifest["parameter_count"],
            "v3_state_shape": manifest["v3_state_shape"],
            "worst": {k: max(c["max_abs"] for c in v) for k, v in checks.items()},
        }
        print(f"[prepare] {arm}: passed {summary[arm]['worst']}", flush=True)
    write_json(out_root / "outputs/deployment/zh-v3-20m-torch-check/summary.json", {
        "arms": summary, "all_passed": all(v["passed"] for v in summary.values()),
    })


# ---- Mac stage: check ------------------------------------------------------------------------------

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
    passed = (
        all(e["outside_tolerance"] == 0 for e in st_errors)
        and all(c["rows_outside_tolerance"] == 0 for c in kv_checks)
    )
    payload = {
        "arm": arm,
        "passed": passed,
        "v3_state_shape": lm.shape.to_dict(),
        "stateless_max_abs": max(e["max_abs"] for e in st_errors),
        "traced_kv_max_abs": max(c["max_abs"] for c in kv_checks),
        "stateless": st_errors,
        "kv_checks": kv_checks,
        "environment": environment(),
    }
    write_json(out_path, payload)
    print(f"[check] {arm}: passed={passed} st_max={payload['stateless_max_abs']:.3g} kv_max={payload['traced_kv_max_abs']:.3g}", flush=True)
    return payload


def stage_check(a):
    out_dir = fresh(Path(a.output_dir))
    out_dir.mkdir(parents=True)
    results = {arm: run_check_arm(arm, out_dir / f"{arm}.json") for arm in parse_arms(a.arm, allow_auto=True)}
    write_json(out_dir / "summary.json", {"arms": results, "passed": all(r["passed"] for r in results.values())})


# ---- Mac stage: build ------------------------------------------------------------------------------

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
        record["stateless_fp32_bytes"] = {
            "package": read_json(st_fp32 / "manifest.json")["package_bytes"],
            "weights_bin": read_json(st_fp32 / "manifest.json")["weight_bin_bytes"],
        }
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
            "separate_package_bytes": src_man["separate_package_bytes"],
            "weight_bin_bytes": src_man["weight_bin_bytes"],
            "separate_weight_bin_bytes": src_man["separate_weight_bin_bytes"],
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
        compiled_weight_bytes = (
            sum(p.stat().st_size for p in (compiled / "weights").rglob("*") if p.is_file())
            if (compiled / "weights").is_dir() else 0
        )
        shutil.rmtree(arm_dir / "_compiled_tmp")

        record["v3_state_shape"] = int8_man["v3_state_shape"]
        record["kv_int8_align"] = {
            "passed": int8_align["passed"],
            "max_abs": max(c["max_abs"] for c in int8_align["checks"]),
            "package_bytes": int8_man["package_bytes"],
            "separate_package_bytes": int8_man["separate_package_bytes"],
            "weight_bin_bytes": int8_man["weight_bin_bytes"],
            "separate_weight_bin_bytes": int8_man["separate_weight_bin_bytes"],
            "compiled_mlmodelc_bytes": compiled_bytes,
            "compiled_weights_bytes": compiled_weight_bytes,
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


# ---- Mac stage: mixed kvbatch-v4 (v2) / kvbatch-v5 (v3) measure & loadorder -----------------------

def package_state_spec(manifest: dict) -> dict:
    """Extract state geometry for either kvbatch-v4 (v2) or kvbatch-v5 (v3) merged packages."""
    kv_str = manifest.get("variant", {}).get("kv", "fp32")
    if "v3_state_shape" in manifest:
        return {"is_v3": True, "kv_str": kv_str, **manifest["v3_state_shape"]}
    b = manifest.get("bundle", {})
    m = b.get("model", {})
    kv_shape = manifest.get("kv_shape")
    if kv_shape and len(kv_shape) == 3:
        layers, kv_heads, head_dim = kv_shape
    else:
        layers = b.get("kv_cache_layers") or m.get("n_layers", 9)
        heads_fb = m.get("n_heads", 6)
        kv_heads = b.get("n_kv_heads") or m.get("n_kv_heads") or heads_fb
        head_dim = b.get("head_dim") or (m.get("d_model", 384) // heads_fb)
    vocab = b.get("vocab_size") or m.get("vocab_size") or VOCAB
    return {
        "is_v3": False,
        "kv_str": kv_str,
        "kv_layers": int(layers),
        "kv_heads": int(kv_heads),
        "head_dim": int(head_dim),
        "conv_layers": 0,
        "conv_window": 0,
        "d_model": int(m.get("d_model", 384)),
        "has_qkv_conv": False,
        "attn_layers": int(layers),
        "qkv_window": 0,
        "qkv_width": 0,
        "vocab": int(vocab),
    }


def make_feeds(spec: dict, rng, prompt: int = 48, steps: int = 16, rows: int = 16, score_tokens: int = 16):
    kv = np.float16 if spec["kv_str"] == "fp16" else np.float32
    kv_l, kv_h, hd, vocab = spec["kv_layers"], spec["kv_heads"], spec["head_dim"], spec["vocab"]
    k = lambda *shp: rng.standard_normal(shp).astype(kv)

    def conv_pref(fill_rand: bool):
        d = {}
        if spec["conv_layers"] > 0:
            arr = k(spec["conv_layers"], 1, spec["conv_window"], spec["d_model"]) if fill_rand else np.zeros((spec["conv_layers"], 1, spec["conv_window"], spec["d_model"]), kv)
            d["prefix_conv"] = arr
        if spec["has_qkv_conv"]:
            arr = k(spec["attn_layers"], 1, spec["qkv_window"], spec["qkv_width"]) if fill_rand else np.zeros((spec["attn_layers"], 1, spec["qkv_window"], spec["qkv_width"]), kv)
            d["prefix_qkv"] = arr
        return d

    def conv_priv(batch: int, fill_rand: bool):
        d = {}
        if spec["conv_layers"] > 0:
            arr = k(spec["conv_layers"], batch, spec["conv_window"], spec["d_model"]) if fill_rand else np.zeros((spec["conv_layers"], batch, spec["conv_window"], spec["d_model"]), kv)
            d["conv_cache"] = arr
        if spec["has_qkv_conv"]:
            arr = k(spec["attn_layers"], batch, spec["qkv_window"], spec["qkv_width"]) if fill_rand else np.zeros((spec["attn_layers"], batch, spec["qkv_window"], spec["qkv_width"]), kv)
            d["qkv_cache"] = arr
        return d

    shared = lambda n: {
        "prefix_length": np.array([n], np.int32),
        "prefix_key": k(kv_l, 1, kv_h, n, hd),
        "prefix_value": k(kv_l, 1, kv_h, n, hd),
        **conv_pref(True),
    }
    allowed = rng.choice(np.arange(8, vocab), 160, replace=False).astype(np.int32)
    empty = {
        "prefix_length": np.zeros(1, np.int32),
        "prefix_key": np.zeros((kv_l, 1, kv_h, 1, hd), kv),
        "prefix_value": np.zeros((kv_l, 1, kv_h, 1, hd), kv),
        **conv_pref(False),
    }
    one_row = {
        "position": np.zeros(1, np.int32),
        "key_cache": np.zeros((kv_l, 1, kv_h, 1, hd), kv),
        "value_cache": np.zeros((kv_l, 1, kv_h, 1, hd), kv),
        **conv_priv(1, False),
    }
    ids = lambda b, t: rng.integers(8, vocab, (b, t)).astype(np.int32)
    return {
        "prompt": {"input_ids": ids(1, prompt), **empty},
        "extend": {"input_ids": ids(1, 1), **shared(prompt)},
        "decode": [
            {
                "input_ids": ids(rows, 1),
                "position": np.full(rows, own, np.int32),
                "key_cache": k(kv_l, rows, kv_h, own, hd),
                "value_cache": k(kv_l, rows, kv_h, own, hd),
                **conv_priv(rows, True),
                "allowed": allowed,
                **shared(prompt),
            }
            for own in range(1, steps + 1)
        ],
        "score": {"input_ids": ids(rows, score_tokens), "targets": ids(rows, score_tokens), **shared(prompt)},
        "one_row": one_row,
        "allowed": allowed,
    }


def prefix_feed(function: str, feed: dict, all_feeds: dict) -> dict:
    if function == "prefix":
        return feed
    extra = {"allowed": all_feeds["allowed"][:1]} if function == "scored" else {}
    return {**feed, **all_feeds["one_row"], **extra}


def timed(model, feed, repeats: int, warmup: int):
    for _ in range(warmup):
        model.predict(feed)
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        model.predict(feed)
        times.append((time.perf_counter() - t) * 1000)
    times.sort()
    return {"p50_ms": round(statistics.median(times), 3), "p95_ms": round(times[int(0.95 * (len(times) - 1))], 3)}


def measure_packages(packages: list[tuple[str, Path]], out_path: Path, prompt: int = 48,
                     own: int = 16, score_tokens: int = 16, repeats: int = 100, warmup: int = 10):
    import coremltools as ct

    rows = []
    for label, pkg in packages:
        manifest = read_json(Path(pkg) / "manifest.json")
        spec = package_state_spec(manifest)
        fns = manifest["functions"]
        models = {
            fn: ct.models.MLModel(str(Path(pkg) / "model.mlpackage"), compute_units=ct.ComputeUnit.CPU_ONLY, function_name=fn)
            for fn in fns
        }
        pre = "prefix" if "prefix" in fns else "scored"
        f16 = make_feeds(spec, np.random.default_rng(1120), prompt, own, 16, score_tokens)
        f12 = make_feeds(spec, np.random.default_rng(1120), prompt, own, 12, score_tokens)
        f10 = make_feeds(spec, np.random.default_rng(1120), prompt, own, 10, score_tokens)
        f4 = make_feeds(spec, np.random.default_rng(1120), prompt, own, 4, score_tokens)
        row = {
            "package": label,
            "is_v3": spec["is_v3"],
            "kv_shape": [spec["kv_layers"], spec["kv_heads"], spec["head_dim"]],
            "conv_layers": spec["conv_layers"],
            "has_qkv_conv": spec["has_qkv_conv"],
            "prefix_via": pre,
            "prompt_prefix": timed(models[pre], prefix_feed(pre, f16["prompt"], f16), repeats, warmup),
            "extend_prefix_1": timed(models[pre], prefix_feed(pre, f16["extend"], f16), repeats, warmup),
            "scored_step_b16": timed(models["scored"], f16["decode"][-1], repeats, warmup),
            "scored_step_b12": timed(models["scored"], f12["decode"][-1], repeats, warmup),
            "scored_step_b10": timed(models["scored"], f10["decode"][-1], repeats, warmup),
            "score_b16": timed(models["score"], f16["score"], repeats, warmup),
            "score_b4": timed(models["score"], f4["score"], repeats, warmup),
        }
        rows.append(row)
        print(json.dumps({k: (v["p50_ms"] if isinstance(v, dict) else v) for k, v in row.items()}), flush=True)
    write_json(out_path, {
        "format": "vimeml_zh_v3_latency_v1",
        "prompt": prompt,
        "own": own,
        "score_tokens": score_tokens,
        "results": rows,
        "environment": environment(),
    })
    return rows


def stage_measure(a):
    pkgs = [(p.partition("=")[0], Path(p.partition("=")[2])) for p in a.packages]
    measure_packages(pkgs, fresh(Path(a.output)), a.prompt, a.own, a.score_tokens, a.repeats, a.warmup)


def _footprint_mib():
    class RUsageV4(ctypes.Structure):
        _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [(f"f{i}", ctypes.c_uint64) for i in range(40)]

    lib = ctypes.CDLL("/usr/lib/libproc.dylib")
    info = RUsageV4()
    if lib.proc_pid_rusage(os.getpid(), 4, ctypes.byref(info)) != 0:
        raise OSError("proc_pid_rusage failed")
    return info.f7 / 2 ** 20, info.f28 / 2 ** 20


def _snap():
    now, peak = _footprint_mib()
    return {"phys_footprint_mib": round(now, 1), "peak_phys_footprint_mib": round(peak, 1)}


def _loadorder_child(spec_arg: dict):
    import coremltools as ct

    rng = np.random.default_rng(1)
    f = make_feeds(spec_arg["state_spec"], rng, spec_arg["prompt"], spec_arg["steps"], 16, spec_arg["score_tokens"])
    order = spec_arg["order"].split(">")
    mem = {"start": _snap()}
    models = {}
    for name in order:
        models[name] = ct.models.CompiledMLModel(spec_arg["compiled"], compute_units=ct.ComputeUnit.CPU_ONLY, function_name=name)
        mem[f"after_load_{name}"] = _snap()
    pre = next(n for n in ("prefix", "logits", "scored") if n in models)
    for round_ in range(spec_arg["rounds"]):
        models[pre].predict(prefix_feed(pre, f["prompt"], f))
        for _ in range(8):
            models[pre].predict(prefix_feed(pre, f["extend"], f))
        if "scored" in models:
            for d in f["decode"]:
                models["scored"].predict(d)
        models["score"].predict(f["score"])
        if round_ == 0:
            mem["after_first_round"] = _snap()
    mem["after_rounds"] = _snap()
    return mem


def run_loadorder(packages: list[tuple[str, Path]], out_path: Path, cache_dir: Path,
                  orders=DEFAULT_ORDERS, prompt: int = 48, steps: int = 16,
                  score_tokens: int = 16, rounds: int = 10, runs: int = 3):
    cache_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for label, pkg in packages:
        manifest = read_json(Path(pkg) / "manifest.json")
        state_spec = package_state_spec(manifest)
        functions = set(manifest["functions"])
        target = cache_dir / f"{label}-{file_sha(Path(pkg) / 'manifest.json')[:12]}.mlmodelc"
        if not target.exists():
            import coremltools as ct
            ct.utils.compile_model(str(Path(pkg) / "model.mlpackage"), str(target))
        for order in orders:
            if not set(order.split(">")) <= functions:
                continue
            spec_arg = {
                "order": order, "compiled": str(target), "state_spec": state_spec,
                "prompt": prompt, "steps": steps, "score_tokens": score_tokens, "rounds": rounds,
            }
            runs_data = []
            for _ in range(runs):
                res = subprocess.run(
                    [sys.executable, str(Path(__file__).resolve()), "loadorder-child", json.dumps(spec_arg)],
                    capture_output=True, text=True, check=True, cwd=ROOT,
                )
                runs_data.append(json.loads(res.stdout.strip().splitlines()[-1]))
            rel = lambda r, k, fld="phys_footprint_mib": r[k][fld] - r["start"]["phys_footprint_mib"]
            row = {k: round(statistics.median(rel(r, k) for r in runs_data), 1) for k in runs_data[0] if k != "start"}
            row["peak"] = round(statistics.median(rel(r, "after_rounds", "peak_phys_footprint_mib") for r in runs_data), 1)
            loads = [k for k in runs_data[0] if k.startswith("after_load_")]
            row["load_peak"] = round(statistics.median(max(rel(r, k, "peak_phys_footprint_mib") for k in loads) for r in runs_data), 1)
            results[f"{label}:{order}"] = {"package": label, "order": order, "median_mib": row, "runs": runs_data}
            print(json.dumps({f"{label}:{order}": row}), flush=True)
    write_json(out_path, {
        "format": "vimeml_zh_v3_loadorder_v1",
        "results": results,
        "environment": environment(),
    })
    return results


def stage_loadorder(a):
    pkgs = [(p.partition("=")[0], Path(p.partition("=")[2])) for p in a.packages]
    run_loadorder(pkgs, fresh(Path(a.output)), Path(a.compiled), a.orders, a.prompt, a.steps, a.score_tokens, a.rounds, a.runs)


# ---- Mac stage: 125-case search parity, prefix/score fixture, incremental & ios --------------------

def run_search_arm(arm: str, package: Path, out_dir: Path) -> dict:
    from vimeml.posttraining.zh_readings import ReadingTable

    out_dir.mkdir(parents=True, exist_ok=True)
    fp32_cases = gen_fixture_dir(ROOT, arm) / "cases.jsonl"
    if not fp32_cases.is_file():
        raise FileNotFoundError(f"Missing FP32 125-case fixture: {fp32_cases}")
    runner = vc.CoreMLRunnerV3(package)
    backend = vc.BatchBackendV3(runner, scored=True)
    lm = vc.BundleLMZhV3(bundle_dir(ROOT, arm))
    sp = lm.processor
    index = zs.Index(sp, ReadingTable(str(ROOT / READINGS)))

    rows, search_ms, rescore_ms = [], [], []
    with open(fp32_cases, encoding="utf-8") as stream:
        for line in stream:
            c = json.loads(line)
            t0 = time.perf_counter()
            ranked, _ = zs.search(backend, sp, index, c["keys"], c["context"], MODE, BEAM, TOPK)
            search_ms.append((time.perf_counter() - t0) * 1000)

            texts = [x[0] for x in ranked]
            t1 = time.perf_counter()
            lm_scores, _ = backend.rescore_candidates(sp, c["context"], texts)
            rescore_ms.append((time.perf_counter() - t1) * 1000)

            top_int8 = [
                {
                    "text": x[0],
                    "gen_score": x[1],
                    "lm_score": None if lm_scores is None else lm_scores[i],
                    "final_score": x[1] if lm_scores is None else (x[1] + LAMBDA * lm_scores[i]),
                }
                for i, x in enumerate(ranked)
            ]
            order = sorted(range(len(top_int8)), key=lambda i: (-top_int8[i]["final_score"], i))
            rescored_int8 = [top_int8[i]["text"] for i in order]

            ref_gen = [(x["text"], x["gen_score"]) for x in c["top"]]
            got_gen = [(x["text"], x["gen_score"]) for x in top_int8]
            ref_dict_gen = dict(ref_gen)
            common_gen = [abs(s - ref_dict_gen[t]) for t, s in got_gen if t in ref_dict_gen]

            ref_final = {x["text"]: x["final_score"] for x in c["top"] if x["final_score"] is not None}
            common_final = [abs(x["final_score"] - ref_final[x["text"]]) for x in top_int8 if x["text"] in ref_final]

            prompt_ok = zs.prompt_ids(sp, c["keys"], c["context"], MODE) == c["prompt_ids"]
            gen_t1_ok = bool(got_gen) and bool(ref_gen) and got_gen[0][0] == ref_gen[0][0]
            res_t1_ok = bool(rescored_int8) and bool(c["rescored"]) and rescored_int8[0] == c["rescored"][0]
            same_set = {x["text"] for x in top_int8} == {x["text"] for x in c["top"]}

            rows.append({
                "id": c["id"],
                "kind": c["kind"],
                "prompt_ok": prompt_ok,
                "gen_top1_equal": gen_t1_ok,
                "rescored_top1_equal": res_t1_ok,
                "same_set": same_set,
                "max_gen_diff": max(common_gen or [0.0]),
                "max_final_diff": max(common_final or [0.0]),
                "search_ms": round(search_ms[-1], 1),
                "rescore_ms": round(rescore_ms[-1], 1),
                "int8_top1": rescored_int8[0] if rescored_int8 else "",
                "fp32_top1": c["rescored"][0] if c["rescored"] else "",
                "top_detail": None if res_t1_ok else top_int8[:2],
            })

    summary = {
        "cases": len(rows),
        "prompt_ids_equal": sum(r["prompt_ok"] for r in rows),
        "gen_top1_equal": sum(r["gen_top1_equal"] for r in rows),
        "rescored_top1_equal": sum(r["rescored_top1_equal"] for r in rows),
        "same_text_set": sum(r["same_set"] for r in rows),
        "max_common_gen_diff": round(max(r["max_gen_diff"] for r in rows), 5),
        "max_common_final_diff": round(max(r["max_final_diff"] for r in rows), 5),
        "rescored_mismatch_ids": [r["id"] for r in rows if not r["rescored_top1_equal"]],
        "gen_mismatch_ids": [r["id"] for r in rows if not r["gen_top1_equal"]],
        "p50_search_ms": round(statistics.median(search_ms), 1),
        "p50_rescore_ms": round(statistics.median(rescore_ms), 1),
    }
    write_json(out_dir / "summary.json", {
        "format": "vimeml_zh_v3_search_check_v1",
        "arm": arm,
        "package_manifest_sha256": file_sha(package / "manifest.json"),
        "summary": summary,
        "environment": environment(),
    })
    with open(out_dir / "cases.jsonl", "w", encoding="utf-8", newline="\n") as stream:
        for r in rows:
            stream.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[search] {arm}: {json.dumps(summary, ensure_ascii=False)}", flush=True)
    return summary


def stage_search(a):
    out_dir = fresh(Path(a.output_dir))
    build_root = Path(a.build_dir)
    results = {}
    for arm in parse_arms(a.arm, allow_auto=True):
        pkg = build_root / arm / f"kv-{a.variant}/int8-merged"
        results[arm] = run_search_arm(arm, pkg, out_dir / arm)
    write_json(out_dir / "summary.json", results)


def run_fixture_arm(arm: str, package: Path, stateless: Path, out_dir: Path) -> dict:
    import coremltools as ct
    from coreml_zh_v1_batch2 import sequence_fixture_cases

    out_dir.mkdir(parents=True, exist_ok=True)
    lm = vc.BundleLMZhV3(bundle_dir(ROOT, arm))
    manifest = vc.verify_merged_kv(package)
    runner = vc.CoreMLRunnerV3(package)
    shape = runner.shape
    st_model = ct.models.MLModel(str(stateless / "model.mlpackage"), compute_units=ct.ComputeUnit.CPU_ONLY)
    stateless_fn = lambda ids: np.asarray(st_model.predict({"input_ids": np.asarray(ids, np.int32)})["logits"], np.float32)

    prefix_rows, worst_step = [], 0.0
    for context in ("晚上一起吃饭吗", "我在地铁上马上到", "明天上午去故宫参观下午逛街", "好"):
        ids = [2] + lm.processor.encode(context)
        one = vc.prefix_call(runner, ids[:-1])
        two = vc.prefix_call(runner, [ids[-2]], vc.prefix_call(runner, ids[:-2])) if len(ids) > 2 else one
        want = stateless_fn([ids])[0, -1]
        allowed = np.sort(np.argsort(-want)[:20]).astype(np.int32)
        step = {
            "input_ids": np.array([[ids[-1]]], np.int32),
            **vc.pack_rows(shape, [vc._empty_row_state(shape)], width=1),
        }
        got_l = runner("logits", {**step, **one})["logits"][0]
        got_l2 = runner("logits", {**step, **two})["logits"][0]
        got_s = vc.first_scores("scored", runner("scored", {**step, **one, "allowed": allowed}))[0]
        want_s = vc._log_softmax(want)[allowed]
        worst_step = max(
            worst_step,
            float(np.abs(got_l - want).max()),
            float(np.abs(got_l2 - want).max()),
            float(np.abs(got_s - want_s).max()),
        )
        prefix_rows.append({"context": context, "ids": ids, "allowed": allowed.tolist()})

    score_rows, worst_score = [], 0.0
    for context, candidates in sequence_fixture_cases():
        ctx_ids = [2] + lm.processor.encode(context)
        seqs = [[2] + lm.processor.encode(context + c) for c in candidates]
        all_seqs = [ctx_ids, *seqs]
        common = min(len(s) for s in all_seqs)
        for i in range(common):
            if any(s[i] != all_seqs[0][i] for s in all_seqs):
                common = i
                break
        head, conts = seqs[0][:common], [s[common:] for s in seqs]
        got, calls = vc.score_continuations(runner, head, conts, prefill="prefix")
        ref = []
        for s in seqs:
            lp = vc._log_softmax(stateless_fn([s])[0])
            ref.append(float(sum(lp[j - 1, s[j]] for j in range(common, len(s)))))
        worst_score = max(worst_score, max(abs(x - y) for x, y in zip(got, ref)))
        score_rows.append({
            "context": context, "candidates": candidates,
            "scores_package": [round(x, 5) for x in got],
            "scores_stateless": [round(x, 5) for x in ref],
            "same_order": list(np.argsort(got)) == list(np.argsort(ref)),
            "calls": calls,
        })
    for fname, rows in (("prefix.jsonl", prefix_rows), ("score.jsonl", score_rows)):
        with open(out_dir / fname, "w", encoding="utf-8", newline="\n") as stream:
            for r in rows:
                stream.write(json.dumps(r, ensure_ascii=False, default=int) + "\n")
    meta = {
        "format": "vime_zh_v3_kv_batch_v5_fixture_v1",
        "arm": arm,
        "package_manifest_sha256": file_sha(package / "manifest.json"),
        "v3_state_shape": manifest["v3_state_shape"],
        "variant": manifest["variant"],
        "max_abs_step_vs_stateless": worst_step,
        "max_abs_score_sum_vs_stateless": worst_score,
        "score_same_order": sum(r["same_order"] for r in score_rows),
        "score_cases": len(score_rows),
    }
    write_json(out_dir / "meta.json", meta)
    print(f"[fixture] {arm}: step_max={worst_step:.3g} score_max={worst_score:.3g} same_order={meta['score_same_order']}/{meta['score_cases']}", flush=True)
    return meta


def stage_fixture(a):
    out = fresh(Path(a.output_dir))
    results = {}
    for arm in parse_arms(a.arm, allow_auto=True):
        arm_root = Path(a.build_dir) / arm
        results[arm] = run_fixture_arm(arm, arm_root / f"kv-{a.variant}/int8-merged", arm_root / "stateless-int8", out / arm)
    write_json(out / "summary.json", results)


def run_incremental_arm(arm: str, package: Path, out_path: Path) -> dict:
    verifier = ROOT / "reference/verify_coreml_incremental_v3.py"
    if not verifier.is_file():
        raise FileNotFoundError(f"Missing incremental verifier: {verifier}")
    inc_meta_p = inc_fixture_dir(ROOT, arm) / "meta.json"
    policies = read_json(inc_meta_p).get("policies", ["v3_cons_s6", "v3_cons_s7"]) if inc_meta_p.is_file() else ["v3_cons_s6", "v3_cons_s7"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    res = subprocess.run(
        [
            sys.executable, "-X", "utf8", str(verifier),
            "--bundle", str(bundle_dir(ROOT, arm)),
            "--coreml-package", str(package),
            "--fixtures", str(inc_fixture_dir(ROOT, arm)),
            "--readings", str(ROOT / READINGS),
            "--repo-src", str(ROOT / "src"),
            "--policies", *policies,
            "--min-step-match", "0.95",
        ],
        capture_output=True, text=True, check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(f"incremental check failed for {arm}: stdout={res.stdout}\nstderr={res.stderr}")
    payload = json.loads(res.stdout.strip().splitlines()[-1])
    write_json(out_path, payload)
    print(f"[incremental] {arm}: {json.dumps(payload, ensure_ascii=False)}", flush=True)
    return payload


def stage_incremental(a):
    out_dir = fresh(Path(a.output_dir))
    out_dir.mkdir(parents=True)
    results = {}
    for arm in parse_arms(a.arm, allow_auto=True):
        pkg = Path(a.build_dir) / arm / f"kv-{a.variant}/int8-merged"
        results[arm] = run_incremental_arm(arm, pkg, out_dir / f"{arm}.json")
    write_json(out_dir / "summary.json", results)


def run_ios_arm(
    arm: str,
    package: Path,
    alignment: Path,
    search_dir: Path,
    fixture_dir: Path,
    out_dir: Path,
    incremental_json: Path | None = None,
) -> dict:
    manifest = vc.verify_merged_kv(package)
    pkg_sha = file_sha(package / "manifest.json")
    gate = read_json(alignment)
    if gate.get("format") != vc.KV_ALIGNMENT_FORMAT or not gate.get("passed") or gate["coreml_manifest_sha256"] != pkg_sha:
        raise ValueError(f"{arm}: passed stateless INT8 alignment required before iOS packaging")
    variant = manifest["variant"]["name"]
    _, tag = ARMS[arm]
    resource = f"TinyChineseV3{tag}KVBatchV5{variant.replace('-', '').upper()}INT8.mlmodelc"
    fresh_directory(out_dir)
    resources = out_dir / "Resources"
    resources.mkdir()
    compiled = compile_mlmodelc(package, out_dir / "_compile")
    shutil.copytree(compiled, resources / resource)
    shutil.rmtree(out_dir / "_compile")
    for fname in ("prefix.jsonl", "score.jsonl", "meta.json"):
        shutil.copyfile(fixture_dir / fname, out_dir / f"KVBatchV5Fixture-{arm}-{variant}-{fname}")
    b = manifest["bundle"]
    section = {
        "arm": arm,
        "resource": resource,
        "variant": manifest["variant"],
        "source_manifest_sha256": pkg_sha,
        "compiled_bytes": dir_bytes(resources / resource),
        "compiled_files_sha256": {n: e["sha256"] for n, e in v2.inventory(resources / resource, hashes=True).items()},
        "v3_state_shape": manifest["v3_state_shape"],
        "cont_id": 37,
        "default_incremental_policy": "v3_cons_s7",
        "fast_incremental_policy": "v3_s7_b12_g4",
        "supported_incremental_policies": ["v3_cons_s7", "v3_s7_b12_g4", "v3_s7_b10_g4_m25", "v3_s6_b12_g4", "v3_cons_s6"],
        "functions": manifest["functions"],
        "loading": manifest["loading"],
        "alignment_tolerance": gate["tolerance"],
        "alignment_sha256": file_sha(alignment),
        "search_check": read_json(search_dir / "summary.json")["summary"],
        "incremental_check": read_json(incremental_json) if (incremental_json and incremental_json.is_file()) else None,
    }
    write_json(resources / f"VimeLMManifestZhV3-{arm}-{variant}.json", {
        "format": "vime_ios_lm_zh_v3_kv_batch_v5",
        "bundle_manifest_sha256": b["bundle_manifest_sha256"],
        "tokenizer_sha256": b["tokenizer_sha256"],
        "kv_batch_v5": section,
    })
    write_json(out_dir / "manifest.json", {
        "format": "vimeml_zh_v3_ios_resources_v1",
        "arm": arm,
        "resource": resource,
        "compiled_bytes": section["compiled_bytes"],
        "files": v2.inventory(out_dir),
    })
    print(f"[ios] {arm}: {resource} ({section['compiled_bytes']:,} bytes)", flush=True)
    return section


def stage_ios(a):
    out = fresh(Path(a.output_dir))
    results = {}
    for arm in parse_arms(a.arm, allow_auto=True):
        arm_root = Path(a.build_dir) / arm
        inc_json = Path(a.incremental_dir) / f"{arm}.json" if a.incremental_dir else None
        results[arm] = run_ios_arm(
            arm,
            arm_root / f"kv-{a.variant}/int8-merged",
            arm_root / f"kv-{a.variant}/int8-merged-align/alignment.json",
            Path(a.search_dir) / arm,
            Path(a.fixture_dir) / arm,
            out / arm,
            inc_json,
        )
    write_json(out / "summary.json", results)


def stage_run_all(a):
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
    if a.v2_package:
        v2_path = Path(a.v2_package)
        if v2_path.is_dir():
            all_pkgs.insert(0, ("v2_inc_kl_r2", v2_path))

    lat48 = measure_packages(all_pkgs, out / "latency-p48.json", prompt=48) if all_pkgs else []
    lat80 = measure_packages(all_pkgs, out / "latency-p80.json", prompt=80) if all_pkgs else []
    load_res = run_loadorder(all_pkgs, out / "loadorder.json", out / "_compiled-mem") if all_pkgs else {}
    if (out / "_compiled-mem").exists():
        shutil.rmtree(out / "_compiled-mem")

    search_res, fixture_res, inc_res, ios_res = {}, {}, {}, {}
    for arm, pkg in built_pkgs:
        arm_build = out / "build" / arm
        search_res[arm] = run_search_arm(arm, pkg, out / "search" / arm)
        fixture_res[arm] = run_fixture_arm(arm, pkg, arm_build / "stateless-int8", out / "fixture" / arm)
        if (inc_fixture_dir(ROOT, arm) / "trajectories.jsonl").is_file() and (ROOT / "reference/verify_coreml_incremental_v3.py").is_file():
            inc_res[arm] = run_incremental_arm(arm, pkg, out / "incremental" / f"{arm}.json")
        ios_res[arm] = run_ios_arm(
            arm, pkg, arm_build / f"kv-{a.variant}/int8-merged-align/alignment.json",
            out / "search" / arm, out / "fixture" / arm, out / "ios" / arm,
            (out / "incremental" / f"{arm}.json") if arm in inc_res else None,
        )

    write_json(out / "summary.json", {
        "format": "vimeml_zh_v3_mac_run_all_v1",
        "variant": a.variant,
        "arms": list(arms),
        "check": {k: v["passed"] for k, v in check_res.items()},
        "build": build_res,
        "latency_p48": lat48,
        "latency_p80": lat80,
        "loadorder_summary": {k: v["median_mib"] for k, v in load_res.items()},
        "search": search_res,
        "fixture": fixture_res,
        "incremental": inc_res,
        "ios": {k: {"resource": v["resource"], "compiled_bytes": v["compiled_bytes"],
                    "v3_state_shape": v["v3_state_shape"]} for k, v in ios_res.items()},
        "environment": environment(),
    })
    print(f"[DONE] Mac zh-v3 run-all complete -> {out / 'summary.json'}", flush=True)


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "loadorder-child":
        print(json.dumps(_loadorder_child(json.loads(sys.argv[2]))))
        return
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="stage", required=True)

    s = sub.add_parser("prepare")
    s.add_argument("--arm", default="all")
    s.add_argument("--out-root", default=str(ROOT))

    s = sub.add_parser("check")
    s.add_argument("--arm", default="auto")
    s.add_argument("--output-dir", default=str(ROOT / "outputs/deployment/zh-v3-20m-mac-check"))

    s = sub.add_parser("build")
    s.add_argument("--arm", default="auto")
    s.add_argument("--variant", default="fp32kv", choices=list(vc.VARIANTS))
    s.add_argument("--output-dir", default=str(ROOT / "outputs/deployment/zh-v3-20m-mac-build"))

    s = sub.add_parser("measure")
    s.add_argument("output")
    s.add_argument("packages", nargs="+", help="label=<merged package>")
    s.add_argument("--prompt", type=int, default=48)
    s.add_argument("--own", type=int, default=16)
    s.add_argument("--score-tokens", type=int, default=16)
    s.add_argument("--repeats", type=int, default=100)
    s.add_argument("--warmup", type=int, default=10)

    s = sub.add_parser("loadorder")
    s.add_argument("output")
    s.add_argument("packages", nargs="+", help="label=<merged package>")
    s.add_argument("--orders", nargs="+", default=list(DEFAULT_ORDERS))
    s.add_argument("--prompt", type=int, default=48)
    s.add_argument("--steps", type=int, default=16)
    s.add_argument("--score-tokens", type=int, default=16)
    s.add_argument("--rounds", type=int, default=10)
    s.add_argument("--runs", type=int, default=3)
    s.add_argument("--compiled", default=str(ROOT / "outputs/deployment/zh-v3-20m-compiled-mem"))

    s = sub.add_parser("search")
    s.add_argument("--arm", default="auto")
    s.add_argument("--variant", default="fp32kv", choices=list(vc.VARIANTS))
    s.add_argument("--build-dir", default=str(ROOT / "outputs/deployment/zh-v3-20m-mac-build"))
    s.add_argument("--output-dir", default=str(ROOT / "outputs/deployment/zh-v3-20m-mac-search"))

    s = sub.add_parser("fixture")
    s.add_argument("--arm", default="auto")
    s.add_argument("--variant", default="fp32kv", choices=list(vc.VARIANTS))
    s.add_argument("--build-dir", default=str(ROOT / "outputs/deployment/zh-v3-20m-mac-build"))
    s.add_argument("--output-dir", default=str(ROOT / "outputs/deployment/zh-v3-20m-mac-fixture"))

    s = sub.add_parser("incremental")
    s.add_argument("--arm", default="auto")
    s.add_argument("--variant", default="fp32kv", choices=list(vc.VARIANTS))
    s.add_argument("--build-dir", default=str(ROOT / "outputs/deployment/zh-v3-20m-mac-build"))
    s.add_argument("--output-dir", default=str(ROOT / "outputs/deployment/zh-v3-20m-mac-incremental"))

    s = sub.add_parser("ios")
    s.add_argument("--arm", default="auto")
    s.add_argument("--variant", default="fp32kv", choices=list(vc.VARIANTS))
    s.add_argument("--build-dir", default=str(ROOT / "outputs/deployment/zh-v3-20m-mac-build"))
    s.add_argument("--search-dir", default=str(ROOT / "outputs/deployment/zh-v3-20m-mac-search"))
    s.add_argument("--fixture-dir", default=str(ROOT / "outputs/deployment/zh-v3-20m-mac-fixture"))
    s.add_argument("--incremental-dir", default=str(ROOT / "outputs/deployment/zh-v3-20m-mac-incremental"))
    s.add_argument("--output-dir", default=str(ROOT / "outputs/deployment/zh-v3-20m-mac-ios"))

    s = sub.add_parser("run-all")
    s.add_argument("--arm", default="auto")
    s.add_argument("--variant", default="fp32kv", choices=list(vc.VARIANTS))
    s.add_argument("--output-dir", default=str(ROOT / "outputs/deployment/zh-v3-20m-mac"))
    s.add_argument("--v2-package", help="Optional existing zh-v2-20m inc-kl-r2 int8-merged package for side-by-side latency/memory")

    a = p.parse_args()
    {
        "prepare": stage_prepare,
        "check": stage_check,
        "build": stage_build,
        "measure": stage_measure,
        "loadorder": stage_loadorder,
        "search": stage_search,
        "fixture": stage_fixture,
        "incremental": stage_incremental,
        "ios": stage_ios,
        "run-all": stage_run_all,
    }[a.stage](a)


if __name__ == "__main__":
    main()
