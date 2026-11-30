"""Representative 20M Arch2 / Loop Transformer Core ML & Vime Mac deployment driver.

Covers 5 orthogonal representatives from the loop20m KD ablation:
  a0_arch2_l10    unshared Arch2 GQA/RoPE baseline (10L, KV=10)
  a1_deep_l18     iso-param deep-thin unshared control (18L, KV=18, 1 KV head)
  a2_cycle_strict pure weight-tied cycle loop without LoRA (1+8x2+1, KV=18)
  a4_adj_lora     adjacent loop + rank-16 LoRA (highest dev accuracy, KV=18)
  a7_cycle_kvshare cross-loop KV cache sharing + rank-16 LoRA (1+8x2+1, KV=10)

Stages: prepare, check, build, measure, loadorder, search, fixture, ios, run-all.
Reads development split only. Preserves failures cleanly per arm.
"""
import argparse
import ctypes
import hashlib
import json
import os
import random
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

from vimeml.deployment import loop_arch2_coreml as lc, v2, zh_search as zs  # noqa: E402
from vimeml.deployment.bundle import environment, fresh_directory, read_json, write_json as _bundle_write_json  # noqa: E402
from vimeml.training.data import file_sha  # noqa: E402


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    _bundle_write_json(path, value)

REPRESENTATIVE_ARMS = {
    "a0_arch2_l10": "A0Arch2L10",
    "a1_deep_l18": "A1DeepL18",
    "a2_cycle_strict": "A2CycleStrict",
    "a4_adj_lora": "A4AdjLora",
    "a7_cycle_kvshare": "A7CycleKVShare",
}
ARM_ORDER = tuple(REPRESENTATIVE_ARMS)
TOKENIZER_DIR = "artifacts/tokenizers/zh-v13/zh-unigram-12288"
READINGS = "outputs/zh-readings/dict/vime_pinyin.dict.yaml"
PINYIN_FROZEN = "outputs/benchmarks/ime-pinyin-zh-v1/frozen-r1"
DEFAULT_ORDERS = ("score>prefix>scored", "prefix>score", "score>scored", "scored>score")
LAMBDA = 1.6
BEAM = 16
TOPK = 10
MODE = "task"
VOCAB = 12288


def parse_arms(arm_arg: str) -> tuple[str, ...]:
    if arm_arg == "all":
        return ARM_ORDER
    items = tuple(x.strip() for x in arm_arg.split(",") if x.strip())
    unknown = [x for x in items if x not in REPRESENTATIVE_ARMS]
    if unknown or not items:
        raise SystemExit(f"Unknown arm(s): {unknown}. Valid: {', '.join(ARM_ORDER)}")
    return items


def bundle_dir(root: Path, arm: str) -> Path:
    return root / f"artifacts/releases/{lc.RELEASE_PREFIX}-{arm}/inference"


def reference_dir(root: Path, arm: str) -> Path:
    return root / f"outputs/deployment/{lc.RELEASE_PREFIX}-{arm}-fp32-input"


def torch_check_file(root: Path, arm: str) -> Path:
    return root / f"outputs/deployment/loop20m-torch-check/{arm}-torch-check.json"


def gen_fixture_dir(root: Path, arm: str) -> Path:
    return root / f"outputs/vime-fixtures/zh-generation-loop20m-{arm}-task-r1"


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


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ---- prepare (server / Linux safe) -----------------------------------------------------------------

def _build_fallback_inputs(out_root: Path):
    """Build 125 deterministic development-only (id, kind, keys, context) cases if absent."""
    out = out_root / "outputs/vime-fixtures/zh-generation-loop20m-inputs-r1"
    cases_path = out / "cases.jsonl"
    if cases_path.is_file():
        return cases_path
    frozen = ROOT / PINYIN_FROZEN
    if not (frozen / "development.jsonl").is_file():
        return None
    from vimeml.benchmarks import pinyin_gen_zh as pg

    records, contexts = pg.load_set(frozen, split="development")
    by_kind = {"full": [], "mixed": [], "initials": []}
    for rec in records:
        ctx = contexts.get(rec["id"], "")
        for kind, keys in pg.inputs(rec):
            by_kind[kind].append({"id": f"{rec['id']}/{kind}", "kind": kind, "keys": keys, "context": ctx, "source": rec["source"]})
    rng = random.Random(20261130)
    chosen = []
    targets = {"full": 40, "mixed": 40, "initials": 40}
    for kind, limit in targets.items():
        pool = list(by_kind[kind])
        rng.shuffle(pool)
        chosen.extend({"id": r["id"], "kind": r["kind"], "keys": r["keys"], "context": r["context"]} for r in pool[:limit])
    hand = [
        ("hand-01", "full", "nihao", ""),
        ("hand-02", "full", "zhongwenshurufa", ""),
        ("hand-03", "initials", "wmmtjm", "明天上午"),
        ("hand-04", "mixed", "woshizgm", "你好，"),
        ("hand-05", "full", "jintiantianqihenhao", "早上起来"),
    ]
    for cid, kind, keys, ctx in hand:
        chosen.append({"id": cid, "kind": kind, "keys": keys, "context": ctx})
    out.mkdir(parents=True, exist_ok=True)
    with open(cases_path, "w", encoding="utf-8", newline="\n") as stream:
        for row in chosen:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    write_json(out / "meta.json", {
        "format": "vime_zh_generation_inputs_v1",
        "split": "development_only",
        "cases": len(chosen),
        "seed": 20261130,
    })
    return cases_path


def stage_prepare(a):
    import torch

    torch.set_num_threads(4)
    out_root = Path(a.out_root).resolve()
    tok_dir = ROOT / TOKENIZER_DIR
    arms = parse_arms(a.arm)
    summary = {}
    for arm in arms:
        ckpt = ROOT / f"artifacts/models/loop20m-{arm}-kd/final.pt"
        if not ckpt.is_file():
            raise FileNotFoundError(f"Missing checkpoint: {ckpt}")
        bdir = bundle_dir(out_root, arm)
        rdir = reference_dir(out_root, arm)
        tchk = torch_check_file(out_root, arm)
        manifest = lc.export_bundle(ckpt, tok_dir, bdir, f"{lc.RELEASE_PREFIX}-{arm}", arm) if not bdir.exists() else lc.verify_bundle(bdir)
        ref_info = lc.prepare_reference(bdir, rdir) if not rdir.exists() else read_json(rdir / "reference.json")

        lm = lc.BundleLMLoop(bdir)
        model = lm.model.float().eval()
        reference = lc.TorchReference(model)
        lc.trace_stateless(model)
        traced = {f: lc.trace_kv(model, f) for f in lc.FUNCTIONS}
        checks = {
            "eager_fp32kv": lc.run_checks(reference, lc.TorchRunnerLoop(model, "fp32"), lc.FUNCTIONS, "fp32kv", strict=True),
            "traced_fp32kv": lc.run_checks(reference, lc.TorchRunnerLoop(model, "fp32", traced), lc.FUNCTIONS, "fp32kv", strict=True),
            "eager_fp16kv": lc.run_checks(reference, lc.TorchRunnerLoop(model, "fp16"), lc.FUNCTIONS, "fp16kv", strict=False),
        }
        failed = [k for k in ("eager_fp32kv", "traced_fp32kv") if any(c["rows_outside_tolerance"] for c in checks[k])]
        if failed:
            raise AssertionError(f"{arm} failed PyTorch fp32kv check: {failed}")
        fp16kv_ok = not any(c["rows_outside_tolerance"] for c in checks["eager_fp16kv"])
        write_json(tchk, {
            "format": "vimeml_loop_arch2_torch_check_v1",
            "arm": arm,
            "passed": True,
            "fp16kv_within_1e2": fp16kv_ok,
            "parameter_count": manifest["parameter_count"],
            "kv_cache_layers": manifest["kv_cache_layers"],
            "n_heads": manifest["n_heads"],
            "n_kv_heads": manifest["n_kv_heads"],
            "forward_cached_max_abs": ref_info["kv_steps"]["max_abs_vs_stateless"],
            "worst_by_mode": {k: max(c["max_abs"] for c in v) for k, v in checks.items()},
            **checks,
            "environment": environment(),
        })
        summary[arm] = {
            "passed": True,
            "fp16kv_within_1e2": fp16kv_ok,
            "params": manifest["parameter_count"],
            "kv_cache_layers": manifest["kv_cache_layers"],
            "worst": {k: max(c["max_abs"] for c in v) for k, v in checks.items()},
        }
        print(f"[prepare] {arm}: passed {summary[arm]['worst']}", flush=True)

    _build_fallback_inputs(out_root)
    dict_src = ROOT / "outputs/zh-readings/dict"
    dict_dst = out_root / "outputs/zh-readings/dict"
    dict_dst.mkdir(parents=True, exist_ok=True)
    for fname in ("vime_pinyin.dict.yaml", "SOURCE.txt"):
        src_f = dict_src / fname
        dst_f = dict_dst / fname
        if src_f.is_file() and not dst_f.exists():
            shutil.copyfile(src_f, dst_f)

    write_json(out_root / "outputs/deployment/loop20m-torch-check/summary.json", {
        "arms": summary, "all_passed": all(v["passed"] for v in summary.values()),
    })


# ---- Mac stage: check ------------------------------------------------------------------------------

def run_check_arm(arm: str, out_path: Path) -> dict:
    import torch

    torch.set_num_threads(4)
    lm = lc.BundleLMLoop(bundle_dir(ROOT, arm))
    info, arrays = lc.read_reference(reference_dir(ROOT, arm), lm)
    model = lm.model.float().eval()
    st_errors = []
    with torch.inference_mode():
        for name, case in info["cases"].items():
            actual = model(torch.from_numpy(arrays[name + "_input_ids"].copy()).long()).numpy()
            valid = case["valid_prefix"]
            st_errors.append({"case": name, **lc.error_distribution(arrays[name + "_logits"][:, :valid], actual[:, :valid])})
    lc.trace_stateless(model)
    traced = {f: lc.trace_kv(model, f) for f in lc.FUNCTIONS}
    kv_checks = lc.run_checks(lc.TorchReference(model), lc.TorchRunnerLoop(model, "fp32", traced), lc.FUNCTIONS, "fp32kv", strict=True)
    passed = (
        all(e["outside_tolerance"] == 0 for e in st_errors)
        and all(c["rows_outside_tolerance"] == 0 for c in kv_checks)
    )
    payload = {
        "arm": arm,
        "passed": passed,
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
    results = {arm: run_check_arm(arm, out_dir / f"{arm}.json") for arm in parse_arms(a.arm)}
    write_json(out_dir / "summary.json", {"arms": results, "passed": all(r["passed"] for r in results.values())})


# ---- Mac stage: build (stateless FP32/INT8 + KV v4 FP32/INT8 + compiled size) ----------------------

def run_build_arm(arm: str, variant: str, arm_dir: Path) -> dict:
    bdir = bundle_dir(ROOT, arm)
    rdir = reference_dir(ROOT, arm)
    arm_dir.mkdir(parents=True, exist_ok=True)
    record = {"arm": arm, "variant": variant, "status": "ok"}

    try:
        st_fp32 = arm_dir / "stateless-fp32"
        st_align = arm_dir / "stateless-align-fp32"
        st_int8 = arm_dir / "stateless-int8"
        lc.convert_stateless(bdir, st_fp32)
        align_st = lc.align_stateless(bdir, st_fp32, rdir, st_align)
        record["stateless_fp32_align"] = {"passed": align_st["passed"], "max_abs": align_st["summary"]["max_abs"]}
        record["stateless_fp32_bytes"] = {
            "package": read_json(st_fp32 / "manifest.json")["package_bytes"],
            "weights_bin": read_json(st_fp32 / "manifest.json")["weight_bin_bytes"],
        }
        if not align_st["passed"]:
            raise RuntimeError(f"Stateless FP32 alignment failed (max={align_st['summary']['max_abs']})")
        lc.compress_stateless(st_fp32, st_int8, st_align / "alignment.json")
        st_int8_man = read_json(st_int8 / "manifest.json")
        record["stateless_int8_bytes"] = {
            "package": st_int8_man["package_bytes"],
            "weights_bin": st_int8_man["weight_bin_bytes"],
            "per_channel_constants": len(st_int8_man["compression"]["per_channel_constants"]),
        }

        kv_dir = arm_dir / f"kv-{variant}"
        kv_dir.mkdir()
        for fn in lc.FUNCTIONS:
            lc.convert_kv(bdir, kv_dir / f"src-{fn}", fn, variant)
        lc.merge_kv({fn: kv_dir / f"src-{fn}" for fn in lc.FUNCTIONS}, kv_dir / "src-merged")
        src_man = read_json(kv_dir / "src-merged/manifest.json")
        src_align = lc.align_kv(kv_dir / "src-merged", bdir, kv_dir / "src-merged-align")
        record["kv_src_align"] = {
            "passed": src_align["passed"],
            "max_abs": max(c["max_abs"] for c in src_align["checks"]),
            "package_bytes": src_man["package_bytes"],
            "separate_package_bytes": src_man["separate_package_bytes"],
            "weight_bin_bytes": src_man["weight_bin_bytes"],
            "separate_weight_bin_bytes": src_man["separate_weight_bin_bytes"],
        }
        if not src_align["passed"]:
            raise RuntimeError(f"KV source alignment failed (max={record['kv_src_align']['max_abs']})")

        for fn in lc.FUNCTIONS:
            lc.compress_kv(kv_dir / f"src-{fn}", kv_dir / f"int8-{fn}", kv_dir / "src-merged-align/alignment.json")
        lc.merge_kv({fn: kv_dir / f"int8-{fn}" for fn in lc.FUNCTIONS}, kv_dir / "int8-merged")
        int8_man = read_json(kv_dir / "int8-merged/manifest.json")
        int8_align = lc.align_kv(kv_dir / "int8-merged", bdir, kv_dir / "int8-merged-align", stateless=st_int8)

        compiled = compile_mlmodelc(kv_dir / "int8-merged", arm_dir / "_compiled_tmp")
        compiled_bytes = dir_bytes(compiled)
        compiled_weight_bytes = sum(p.stat().st_size for p in (compiled / "weights").rglob("*") if p.is_file()) if (compiled / "weights").is_dir() else 0
        shutil.rmtree(arm_dir / "_compiled_tmp")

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
    results = {arm: run_build_arm(arm, a.variant, out_dir / arm) for arm in parse_arms(a.arm)}
    write_json(out_dir / "build-summary.json", results)


# ---- Mac stage: shape-agnostic measure & loadorder --------------------------------------------------

def package_kv_shape(manifest: dict) -> dict:
    """Extract (layers, heads, kv_heads, head_dim, vocab, kv_dtype) for both LoopArch2 and zh-v2-20m."""
    b = manifest.get("bundle", {})
    m = b.get("model", {})
    kv_shape = manifest.get("kv_shape")
    if kv_shape and len(kv_shape) == 3:
        layers, kv_heads, head_dim = kv_shape
    else:
        layers = b.get("kv_cache_layers") or m.get("n_layers", 9)
        heads_fallback = m.get("n_heads", 6)
        kv_heads = b.get("n_kv_heads") or m.get("n_kv_heads") or heads_fallback
        head_dim = b.get("head_dim") or (m.get("d_model", 384) // heads_fallback)
    vocab = b.get("vocab_size") or m.get("vocab_size") or VOCAB
    kv_str = manifest.get("variant", {}).get("kv", "fp32")
    return {
        "layers": int(layers),
        "kv_heads": int(kv_heads),
        "head_dim": int(head_dim),
        "vocab": int(vocab),
        "kv_str": kv_str,
    }


def make_feeds(shape: dict, rng, prompt: int = 48, steps: int = 16, rows: int = 16, score_tokens: int = 16):
    kv = np.float16 if shape["kv_str"] == "fp16" else np.float32
    layers, kv_heads, head_dim, vocab = shape["layers"], shape["kv_heads"], shape["head_dim"], shape["vocab"]
    k = lambda *shp: rng.standard_normal(shp).astype(kv)
    shared = lambda n: {
        "prefix_length": np.array([n], np.int32),
        "prefix_key": k(layers, 1, kv_heads, n, head_dim),
        "prefix_value": k(layers, 1, kv_heads, n, head_dim),
    }
    allowed = rng.choice(np.arange(8, vocab), 160, replace=False).astype(np.int32)
    empty = {
        "prefix_length": np.zeros(1, np.int32),
        "prefix_key": np.zeros((layers, 1, kv_heads, 1, head_dim), kv),
        "prefix_value": np.zeros((layers, 1, kv_heads, 1, head_dim), kv),
    }
    one_row = {
        "position": np.zeros(1, np.int32),
        "key_cache": np.zeros((layers, 1, kv_heads, 1, head_dim), kv),
        "value_cache": np.zeros((layers, 1, kv_heads, 1, head_dim), kv),
    }
    ids = lambda b, t: rng.integers(8, vocab, (b, t)).astype(np.int32)
    return {
        "prompt": {"input_ids": ids(1, prompt), **empty},
        "extend": {"input_ids": ids(1, 1), **shared(prompt)},
        "decode": [
            {
                "input_ids": ids(rows, 1),
                "position": np.full(rows, own, np.int32),
                "key_cache": k(layers, rows, kv_heads, own, head_dim),
                "value_cache": k(layers, rows, kv_heads, own, head_dim),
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
        shape = package_kv_shape(manifest)
        fns = manifest["functions"]
        models = {
            fn: ct.models.MLModel(str(Path(pkg) / "model.mlpackage"), compute_units=ct.ComputeUnit.CPU_ONLY, function_name=fn)
            for fn in fns
        }
        pre = "prefix" if "prefix" in fns else "scored"
        f = make_feeds(shape, np.random.default_rng(1120), prompt, own, 16, score_tokens)
        row = {
            "package": label,
            "kv_shape": [shape["layers"], shape["kv_heads"], shape["head_dim"]],
            "prefix_via": pre,
            "prompt_prefix": timed(models[pre], prefix_feed(pre, f["prompt"], f), repeats, warmup),
            "extend_prefix_1": timed(models[pre], prefix_feed(pre, f["extend"], f), repeats, warmup),
            "scored_step_b16": timed(models["scored"], f["decode"][-1], repeats, warmup),
            "score_b16": timed(models["score"], f["score"], repeats, warmup),
        }
        rows.append(row)
        print(json.dumps({k: (v["p50_ms"] if isinstance(v, dict) else v) for k, v in row.items()}), flush=True)
    write_json(out_path, {
        "format": "vimeml_loop20m_latency_v1",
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


def _loadorder_child(spec: dict):
    import coremltools as ct

    rng = np.random.default_rng(1)
    f = make_feeds(spec["shape"], rng, spec["prompt"], spec["steps"], 16, spec["score_tokens"])
    order = spec["order"].split(">")
    mem = {"start": _snap()}
    models = {}
    for name in order:
        models[name] = ct.models.CompiledMLModel(spec["compiled"], compute_units=ct.ComputeUnit.CPU_ONLY, function_name=name)
        mem[f"after_load_{name}"] = _snap()
    pre = next(n for n in ("prefix", "logits", "scored") if n in models)
    for round_ in range(spec["rounds"]):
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
        shape = package_kv_shape(manifest)
        functions = set(manifest["functions"])
        target = cache_dir / f"{label}-{file_sha(Path(pkg) / 'manifest.json')[:12]}.mlmodelc"
        if not target.exists():
            import coremltools as ct
            ct.utils.compile_model(str(Path(pkg) / "model.mlpackage"), str(target))
        for order in orders:
            if not set(order.split(">")) <= functions:
                continue
            spec = {
                "order": order, "compiled": str(target), "shape": shape,
                "prompt": prompt, "steps": steps, "score_tokens": score_tokens, "rounds": rounds,
            }
            runs_data = []
            for _ in range(runs):
                res = subprocess.run(
                    [sys.executable, str(Path(__file__).resolve()), "loadorder-child", json.dumps(spec)],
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
        "format": "vimeml_loop20m_loadorder_v1",
        "results": results,
        "environment": environment(),
    })
    return results


def stage_loadorder(a):
    pkgs = [(p.partition("=")[0], Path(p.partition("=")[2])) for p in a.packages]
    run_loadorder(pkgs, fresh(Path(a.output)), Path(a.compiled), a.orders, a.prompt, a.steps, a.score_tokens, a.rounds, a.runs)


# ---- Mac stage: 125-case generation search & rescoring gate -----------------------------------------

def resolve_cases_path(explicit: Path | None) -> Path:
    candidates = [explicit] if explicit else [
        ROOT / "outputs/vime-fixtures/zh-generation-v1-lm-r2/cases.jsonl",
        ROOT / "outputs/vime-fixtures/zh-generation-v2-20m-c40-task-r1/cases.jsonl",
        ROOT / "outputs/vime-fixtures/zh-generation-loop20m-inputs-r1/cases.jsonl",
    ]
    for c in candidates:
        if c and c.is_file():
            return c
    raise FileNotFoundError(f"Could not locate 125-case search inputs in {candidates}")


def _lm_scores_via_runner(runner, sp, context: str, candidates: list[str]):
    from vimeml.benchmarks.zh13_lm_scores import SPECIAL, common_prefix
    if not candidates:
        return None
    ctx_ids = [SPECIAL["bos"], *sp.encode(context)]
    seqs = []
    ctx_limit = runner.shape.context
    for cand in candidates:
        piece = sp.encode(context + cand)
        if sp.decode(piece) != context + cand:
            return None
        seq = [SPECIAL["bos"], *piece]
        if not 1 <= len(seq) - 1 <= ctx_limit:
            return None
        seqs.append(seq)
    common = common_prefix([ctx_ids, *seqs])
    if common < 1 or any(len(s) <= common for s in seqs):
        return None
    head, conts = seqs[0][:common], [s[common:] for s in seqs]
    scores, _ = lc.score_continuations(runner, head, conts, prefill="prefix")
    return scores


def ensure_fp32_fixture(arm: str, cases_in: Path) -> Path:
    fdir = gen_fixture_dir(ROOT, arm)
    out_cases = fdir / "cases.jsonl"
    if out_cases.is_file():
        return out_cases
    import torch
    from vimeml.benchmarks import pinyin_gen_zh as pg
    from vimeml.posttraining.zh_readings import ReadingTable

    torch.set_num_threads(4)
    lm = lc.BundleLMLoop(bundle_dir(ROOT, arm))
    runner = lc.TorchRunnerLoop(lm.model.float().eval(), "fp32")
    backend = lc.BatchBackendLoop(runner, scored=True)
    sp = lm.processor
    index = zs.Index(sp, ReadingTable(str(ROOT / READINGS)))
    rows = []
    with open(cases_in, encoding="utf-8") as stream:
        for line in stream:
            c = json.loads(line)
            ranked, stats = zs.search(backend, sp, index, c["keys"], c["context"], MODE, BEAM, TOPK)
            texts = [t for t, _, _ in ranked]
            lm_scores = pg.prior_scores(lm.model, sp, c["context"], texts, "cpu") if texts else None
            top = [
                {
                    "text": t, "ids": ids, "gen_score": round(s, 5),
                    "lm_score": None if lm_scores is None else round(lm_scores[i], 5),
                    "final_score": None if lm_scores is None else round(s + LAMBDA * lm_scores[i], 5),
                }
                for i, (t, s, ids) in enumerate(ranked)
            ]
            order = sorted(range(len(top)), key=lambda i: (-(top[i]["final_score"] if lm_scores else top[i]["gen_score"]), i))
            rows.append({
                "id": c["id"], "kind": c["kind"], "keys": c["keys"], "context": c["context"],
                "prompt_ids": zs.prompt_ids(sp, c["keys"], c["context"], MODE),
                "top": top, "rescored": [top[i]["text"] for i in order],
                "decode_calls": stats.calls, "decode_rows": stats.rows,
            })
    fdir.mkdir(parents=True, exist_ok=True)
    with open(out_cases, "w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    write_json(fdir / "meta.json", {
        "format": "vime_zh_generation_fixture_loop20m_v1",
        "arm": arm,
        "source_cases": str(cases_in.relative_to(ROOT)) if cases_in.is_relative_to(ROOT) else cases_in.name,
        "cases": len(rows),
        "search": {"mode": MODE, "beam": BEAM, "topk": TOPK},
        "rescoring": {"lambda": LAMBDA},
    })
    return out_cases


def run_search_arm(arm: str, package: Path, out_dir: Path, cases_in: Path) -> dict:
    from vimeml.posttraining.zh_readings import ReadingTable

    out_dir.mkdir(parents=True, exist_ok=True)
    fp32_cases = ensure_fp32_fixture(arm, cases_in)
    runner = lc.CoreMLRunnerLoop(package)
    backend = lc.BatchBackendLoop(runner, scored=True)
    lm = lc.BundleLMLoop(bundle_dir(ROOT, arm))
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
            lm_scores = _lm_scores_via_runner(runner, sp, c["context"], texts)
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
        "format": "vimeml_loop20m_search_check_v1",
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
    cases_in = resolve_cases_path(Path(a.cases) if a.cases else None)
    build_root = Path(a.build_dir)
    results = {}
    for arm in parse_arms(a.arm):
        pkg = build_root / arm / f"kv-{a.variant}/int8-merged"
        results[arm] = run_search_arm(arm, pkg, out_dir / arm, cases_in)
    write_json(out_dir / "summary.json", results)


# ---- Mac stage: fixture & ios ----------------------------------------------------------------------

def run_fixture_arm(arm: str, package: Path, stateless: Path, out_dir: Path) -> dict:
    import coremltools as ct
    import torch
    from coreml_zh_v1_batch2 import sequence_fixture_cases
    from vimeml.benchmarks.zh13_lm_scores import score_item

    out_dir.mkdir(parents=True, exist_ok=True)
    lm = lc.BundleLMLoop(bundle_dir(ROOT, arm))
    manifest = lc.verify_merged_kv(package)
    runner = lc.CoreMLRunnerLoop(package)
    shape = runner.shape
    st_model = ct.models.MLModel(str(stateless / "model.mlpackage"), compute_units=ct.ComputeUnit.CPU_ONLY)
    stateless_fn = lambda ids: np.asarray(st_model.predict({"input_ids": np.asarray(ids, np.int32)})["logits"], np.float32)

    prefix_rows, worst_step = [], 0.0
    for context in ("晚上一起吃饭吗", "我在地铁上马上到", "明天上午去故宫参观下午逛街", "好"):
        ids = [2] + lm.processor.encode(context)
        one = lc.prefix_call(runner, ids[:-1])
        two = lc.prefix_call(runner, [ids[-2]], lc.prefix_call(runner, ids[:-2])) if len(ids) > 2 else one
        want = stateless_fn([ids])[0, -1]
        allowed = np.sort(np.argsort(-want)[:20]).astype(np.int32)
        step = {
            "input_ids": np.array([[ids[-1]]], np.int32),
            "position": np.zeros(1, np.int32),
            "key_cache": lc.empty_cache(shape),
            "value_cache": lc.empty_cache(shape),
        }
        got_l = runner("logits", {**step, **one})["logits"][0]
        got_l2 = runner("logits", {**step, **two})["logits"][0]
        got_s = lc.first_scores("scored", runner("scored", {**step, **one, "allowed": allowed}))[0]
        want_s = lc._log_softmax(want)[allowed]
        worst_step = max(
            worst_step,
            float(np.abs(got_l - want).max()),
            float(np.abs(got_l2 - want).max()),
            float(np.abs(got_s - want_s).max()),
        )
        prefix_rows.append({"context": context, "ids": ids, "allowed": allowed.tolist()})

    score_rows, worst_score = [], 0.0
    model = lm.model.float().eval()
    for context, candidates in sequence_fixture_cases():
        with torch.inference_mode():
            rule = score_item(model, lm.processor, context, candidates)
        common = rule["common_prefix_tokens_including_bos"]
        seqs = [[2] + lm.processor.encode(context + c) for c in candidates]
        head, conts = seqs[0][:common], [s[common:] for s in seqs]
        got, calls = lc.score_continuations(runner, head, conts, prefill="prefix")
        ref = []
        for s in seqs:
            lp = lc._log_softmax(stateless_fn([s])[0])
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
        "format": "vime_zh_loop20m_kv_batch_v4_fixture_v1",
        "arm": arm,
        "package_manifest_sha256": file_sha(package / "manifest.json"),
        "variant": manifest["variant"],
        "max_abs_step_vs_stateless": worst_step,
        "max_abs_score_sum_vs_stateless": worst_score,
        "score_same_order": sum(r["same_order"] for r in score_rows),
        "score_cases": len(score_rows),
    }
    write_json(out_dir / "meta.json", meta)
    print(f"[fixture] {arm}: step_max={worst_step:.3g} score_max={worst_score:.3g} same_order={meta['score_same_order']}/{meta['score_cases']}", flush=True)
    return meta


def run_ios_arm(arm: str, package: Path, alignment: Path, search_dir: Path, fixture_dir: Path, out_dir: Path) -> dict:
    manifest = lc.verify_merged_kv(package)
    pkg_sha = file_sha(package / "manifest.json")
    gate = read_json(alignment)
    if gate.get("format") != lc.KV_ALIGNMENT_FORMAT or not gate.get("passed") or gate["coreml_manifest_sha256"] != pkg_sha:
        raise ValueError(f"{arm}: passed stateless INT8 alignment required before iOS packaging")
    variant = manifest["variant"]["name"]
    tag = REPRESENTATIVE_ARMS[arm]
    resource = f"TinyChineseLoop20M{tag}KVBatchV4{variant.replace('-', '').upper()}INT8.mlmodelc"
    fresh_directory(out_dir)
    resources = out_dir / "Resources"
    resources.mkdir()
    compiled = compile_mlmodelc(package, out_dir / "_compile")
    shutil.copytree(compiled, resources / resource)
    shutil.rmtree(out_dir / "_compile")
    for fname in ("prefix.jsonl", "score.jsonl", "meta.json"):
        shutil.copyfile(fixture_dir / fname, out_dir / f"KVBatchV4Fixture-{arm}-{variant}-{fname}")
    b = manifest["bundle"]
    section = {
        "arm": arm,
        "resource": resource,
        "variant": manifest["variant"],
        "source_manifest_sha256": pkg_sha,
        "compiled_bytes": dir_bytes(resources / resource),
        "compiled_files_sha256": {n: e["sha256"] for n, e in v2.inventory(resources / resource, hashes=True).items()},
        "kv_cache_layers": b["kv_cache_layers"],
        "n_heads": b["n_heads"],
        "n_kv_heads": b["n_kv_heads"],
        "head_dim": b["head_dim"],
        "predict_context_mode": "single_bos_nl",
        "predict_context_note": "Format multi-turn predict prompts as [BOS, turn1, '\\n', ..., prefix]; avoid mid-sequence EOS->BOS.",
        "functions": manifest["functions"],
        "loading": manifest["loading"],
        "alignment_tolerance": gate["tolerance"],
        "alignment_sha256": file_sha(alignment),
        "search_check": read_json(search_dir / "summary.json")["summary"],
    }
    write_json(resources / f"VimeLMManifestZhLoop20M-{arm}-{variant}.json", {
        "format": "vime_ios_lm_zh_loop20m_kv_batch_v4",
        "bundle_manifest_sha256": b["bundle_manifest_sha256"],
        "tokenizer_sha256": b["tokenizer_sha256"],
        "kv_batch_v4": section,
    })
    write_json(out_dir / "manifest.json", {
        "format": "vimeml_zh_loop20m_ios_resources_v1",
        "arm": arm,
        "resource": resource,
        "compiled_bytes": section["compiled_bytes"],
        "files": v2.inventory(out_dir),
    })
    print(f"[ios] {arm}: {resource} ({section['compiled_bytes']:,} bytes)", flush=True)
    return section


def stage_fixture(a):
    out = fresh(Path(a.output_dir))
    results = {}
    for arm in parse_arms(a.arm):
        arm_root = Path(a.build_dir) / arm
        results[arm] = run_fixture_arm(arm, arm_root / f"kv-{a.variant}/int8-merged", arm_root / "stateless-int8", out / arm)
    write_json(out / "summary.json", results)


def stage_ios(a):
    out = fresh(Path(a.output_dir))
    results = {}
    for arm in parse_arms(a.arm):
        arm_root = Path(a.build_dir) / arm
        results[arm] = run_ios_arm(
            arm,
            arm_root / f"kv-{a.variant}/int8-merged",
            arm_root / f"kv-{a.variant}/int8-merged-align/alignment.json",
            Path(a.search_dir) / arm,
            Path(a.fixture_dir) / arm,
            out / arm,
        )
    write_json(out / "summary.json", results)


def stage_run_all(a):
    out = fresh(Path(a.output_dir))
    out.mkdir(parents=True)
    arms = parse_arms(a.arm)
    cases_in = resolve_cases_path(Path(a.cases) if a.cases else None)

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
            all_pkgs.insert(0, ("v2_c40", v2_path))

    lat48 = measure_packages(all_pkgs, out / "latency-p48.json", prompt=48) if all_pkgs else []
    lat80 = measure_packages(all_pkgs, out / "latency-p80.json", prompt=80) if all_pkgs else []
    load_res = run_loadorder(all_pkgs, out / "loadorder.json", out / "_compiled-mem") if all_pkgs else {}
    if (out / "_compiled-mem").exists():
        shutil.rmtree(out / "_compiled-mem")

    search_res, fixture_res, ios_res = {}, {}, {}
    for arm, pkg in built_pkgs:
        arm_build = out / "build" / arm
        search_res[arm] = run_search_arm(arm, pkg, out / "search" / arm, cases_in)
        fixture_res[arm] = run_fixture_arm(arm, pkg, arm_build / "stateless-int8", out / "fixture" / arm)
        ios_res[arm] = run_ios_arm(
            arm, pkg, arm_build / f"kv-{a.variant}/int8-merged-align/alignment.json",
            out / "search" / arm, out / "fixture" / arm, out / "ios" / arm,
        )

    write_json(out / "summary.json", {
        "format": "vimeml_loop20m_mac_run_all_v1",
        "variant": a.variant,
        "arms": list(arms),
        "cases_used": str(cases_in.relative_to(ROOT)) if cases_in.is_relative_to(ROOT) else cases_in.name,
        "check": {k: v["passed"] for k, v in check_res.items()},
        "build": build_res,
        "latency_p48": lat48,
        "latency_p80": lat80,
        "loadorder_summary": {k: v["median_mib"] for k, v in load_res.items()},
        "search": search_res,
        "fixture": fixture_res,
        "ios": {k: {"resource": v["resource"], "compiled_bytes": v["compiled_bytes"],
                    "kv_shape": [v["kv_cache_layers"], v["n_kv_heads"], v["head_dim"]]} for k, v in ios_res.items()},
        "environment": environment(),
    })
    print(f"[DONE] Mac run-all complete -> {out / 'summary.json'}", flush=True)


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
    s.add_argument("--arm", default="all")
    s.add_argument("--output-dir", default=str(ROOT / "outputs/deployment/loop20m-mac-check"))

    s = sub.add_parser("build")
    s.add_argument("--arm", default="all")
    s.add_argument("--variant", default="fp32kv", choices=list(lc.VARIANTS))
    s.add_argument("--output-dir", default=str(ROOT / "outputs/deployment/loop20m-mac-build"))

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
    s.add_argument("--compiled", default=str(ROOT / "outputs/deployment/loop20m-compiled-mem"))

    s = sub.add_parser("search")
    s.add_argument("--arm", default="all")
    s.add_argument("--variant", default="fp32kv", choices=list(lc.VARIANTS))
    s.add_argument("--build-dir", default=str(ROOT / "outputs/deployment/loop20m-mac-build"))
    s.add_argument("--cases")
    s.add_argument("--output-dir", default=str(ROOT / "outputs/deployment/loop20m-mac-search"))

    s = sub.add_parser("fixture")
    s.add_argument("--arm", default="all")
    s.add_argument("--variant", default="fp32kv", choices=list(lc.VARIANTS))
    s.add_argument("--build-dir", default=str(ROOT / "outputs/deployment/loop20m-mac-build"))
    s.add_argument("--output-dir", default=str(ROOT / "outputs/deployment/loop20m-mac-fixture"))

    s = sub.add_parser("ios")
    s.add_argument("--arm", default="all")
    s.add_argument("--variant", default="fp32kv", choices=list(lc.VARIANTS))
    s.add_argument("--build-dir", default=str(ROOT / "outputs/deployment/loop20m-mac-build"))
    s.add_argument("--search-dir", default=str(ROOT / "outputs/deployment/loop20m-mac-search"))
    s.add_argument("--fixture-dir", default=str(ROOT / "outputs/deployment/loop20m-mac-fixture"))
    s.add_argument("--output-dir", default=str(ROOT / "outputs/deployment/loop20m-mac-ios"))

    s = sub.add_parser("run-all")
    s.add_argument("--arm", default="all")
    s.add_argument("--variant", default="fp32kv", choices=list(lc.VARIANTS))
    s.add_argument("--output-dir", default=str(ROOT / "outputs/deployment/loop20m-mac"))
    s.add_argument("--cases")
    s.add_argument("--v2-package", help="Optional existing zh-v2-20m c40 int8-merged package for side-by-side latency/memory")

    a = p.parse_args()
    {
        "prepare": stage_prepare,
        "check": stage_check,
        "build": stage_build,
        "measure": stage_measure,
        "loadorder": stage_loadorder,
        "search": stage_search,
        "fixture": stage_fixture,
        "ios": stage_ios,
        "run-all": stage_run_all,
    }[a.stage](a)


if __name__ == "__main__":
    main()
