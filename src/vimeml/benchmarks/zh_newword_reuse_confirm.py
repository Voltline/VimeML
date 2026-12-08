"""Preregistered test confirmation of rs-p05 (new-word reuse) against deployed vimeml-zh-v2-20m (colloq-c40),
docs/zh-CN/zh/benchmarks/confirmation-zh-newword-reuse-plan.md. One run; everything the plan fixes is a
constant here. run():

1. checks that the plan and code are committed and unmodified and that every registered file has its SHA256;
2. preflight: regenerates ime-pinyin-zh-newword-v1 development and ime-pinyin-zh-colloq-v1-r1 development for
   rs-p05 with its own prior and compares each input's rescored Top-1 hit with the judged development rows
   (zh_v2_confirm.preflight_check thresholds);
3. writes outputs/benchmarks/zh-newword-reuse-confirmation/consumption.json, builds public-r2 test contexts,
   and generates the three r2 test splits for colloq-c40 and rs-p05 (mode = task, beam = 16, topk = 10,
   own prior, lambda = 1.6);
4. evaluates H1 (newword test subset B, c40 -> rs-p05, rescored Top-1) and Guards 1-3 (colloq-r2 test,
   public-r2 test, newword test subset o) with two-sided 20,000-permutation sentence-cluster sign-flip tests,
   writes summary.json, and closes the attempt;
5. computes descriptive-only runs (nw-ctrl and rs-p05-s2 on the three tests, plus all four models on the two
   r2 development splits) and writes descriptive.json without affecting the decision.
An attempt that has finished is never run again.
"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import queue
import subprocess
import sys
import time

from vimeml.benchmarks import newword_zh as N
from vimeml.benchmarks import pinyin_gen_zh as pg
from vimeml.benchmarks import zh_v2_confirm as v2
from vimeml.training.data import file_sha

PLAN = "docs/zh-CN/zh/benchmarks/confirmation-zh-newword-reuse-plan.md"
SCRIPT = "scripts/zh/benchmarks/confirm_zh_newword_reuse.py"
COLLOQ_R1_FROZEN = "outputs/benchmarks/ime-pinyin-zh-colloq-v1/frozen-r1"
NEWWORD_R1_FROZEN = "outputs/benchmarks/ime-pinyin-zh-newword-v1/frozen-r1"
COLLOQ_R2 = "ime-pinyin-zh-colloq-v1-r2"
PUBLIC_R2 = "ime-pinyin-zh-v1-r2"
NEWWORD_R2 = "ime-pinyin-zh-newword-v1"
COLLOQ_R2_FROZEN = "outputs/benchmarks/ime-pinyin-zh-colloq-v1/frozen-r2"
PUBLIC_R2_FROZEN = "outputs/benchmarks/ime-pinyin-zh-v1/frozen-r2"
NEWWORD_R2_FROZEN = "outputs/benchmarks/ime-pinyin-zh-newword-v1/frozen-r2"
BASE = "outputs/benchmarks/zh-newword-reuse-confirmation"
JUDGED_NEWWORD = "outputs/eval-zh-reuse/newword-reuse-v1/rs-p05/newword"
JUDGED_COLLOQ = "outputs/eval-zh-reuse/newword-reuse-v1/rs-p05/colloq-self"

MODELS = {
    "c40": {
        "checkpoint": "artifacts/models/tiny-zh13-12k-pinyin-colloq-c40/final.pt",
        "sha256": "0ec5ffb110fc3959534858fe1a931f4c177878daa8db33bea861c843ca1c1027",
    },
    "rs-p05": {
        "checkpoint": "artifacts/models/tiny-zh13-12k-pinyin-rs-p05/final.pt",
        "sha256": "31f52f2b88f0884a29ae848fffe263253e4e4101d73e5801f67f186ff09e8cbc",
    },
}
DESCRIPTIVE_MODELS = {
    "nw-ctrl": {
        "checkpoint": "artifacts/models/tiny-zh13-12k-pinyin-nw-ctrl/final.pt",
        "sha256": "f1c55502f7dfcf0d6298f62d3ee2cd48464e62b1fbc6d3e0ebdb0878ab21c000",
    },
    "rs-p05-s2": {
        "checkpoint": "artifacts/models/tiny-zh13-12k-pinyin-rs-p05-s2/final.pt",
        "sha256": "12c74495289236b871beeec64f8d571afdc86d4bc4f8cc5251067034298ca2b2",
    },
}
ALL_MODELS = {**MODELS, **DESCRIPTIVE_MODELS}

SHA256 = {
    v2.TOKENIZER: "68bd37c45bcb018b32b2eef5b241561ab5b6dc1b77c1c3aadcc1b41c4bf47e5a",
    v2.READINGS: "3a1654cd5ce20ecacd88046186c34ad87e748a494f7078f23c1ad15492eb0c8a",
    f"{COLLOQ_R1_FROZEN}/manifest.json": "f94a76df52a31805bccd028e41518ffab2673c8c5367707d7ed758d0c3e88c21",
    f"{NEWWORD_R1_FROZEN}/manifest.json": "5699d9ea2411ac9aa368c0a2447a43231faa36e8390ad228ee9e08ecb4658624",
    f"{JUDGED_NEWWORD}/rows.jsonl": "926b05844511302496e21cede94504911d0d8529dfa4875c156441059c774628",
    f"{JUDGED_COLLOQ}/rows.jsonl": "832c95d1e097852456b343b859c25bc1030ca0e4af375d5cf5810fffe871a74c",
    f"{COLLOQ_R2_FROZEN}/manifest.json": "6018542bc5862d4df8be9e98f1790b70828e5611368900b9098b86d6dac97630",
    f"{COLLOQ_R2_FROZEN}/test-contexts.jsonl": "db72f0514bf9d9c3f03486971a1977d54d10f112b55cc27ab110799fdaf8414c",
    f"{PUBLIC_R2_FROZEN}/manifest.json": "1561cfbcbd2f858e886a3e67a400a84d78a3ef4e4412cdf27b2ce727ff17750e",
    f"{PUBLIC_R2_FROZEN}/development-contexts.jsonl": "bf14016de2f7263c195a4d1ef6a977a00cd2b5d39c3e8e70310e41272e7e8c33",
    f"{NEWWORD_R2_FROZEN}/manifest.json": "6084a42f477a56e8db95b656300a7e03ba0c2e3d387be7c8c9d393b9d389531c",
    f"{NEWWORD_R2_FROZEN}/test-contexts.jsonl": "238616ed66b7151fe237b4dddf3bd20dda6fe11d62d74a19d2c2cfd0113ac3c8",
    **{m["checkpoint"]: m["sha256"] for m in MODELS.values()},
}

COMMITTED = (
    PLAN,
    SCRIPT,
    "src/vimeml/benchmarks/zh_newword_reuse_confirm.py",
    "src/vimeml/benchmarks/newword_zh.py",
    "src/vimeml/benchmarks/pinyin_gen_zh.py",
    "scripts/zh/benchmarks/contexts_pinyin_ime_zh.py",
    "src/vimeml/deployment/zh_search.py",
    "src/vimeml/deployment/zh_torch_backend.py",
    "src/vimeml/benchmarks/zh13_lm_scores.py",
    "src/vimeml/training/zh_desktop.py",
)

CLASSES = ("PER", "LOC", "ORG", "TERM")
SUBSET_ORDER = ("b", "a", "a+b", "o")
SUBSETS = {"b": ("b",), "a": ("a",), "a+b": ("a", "b"), "o": ("o",)}


def decide(h1, colloq_r2, public_r2, newword_o):
    result = {
        "h1": v2.significant_gain(h1),
        "colloq_r2_no_significant_drop": not v2.significant_loss(colloq_r2),
        "public_r2_no_significant_drop": not v2.significant_loss(public_r2),
        "newword_o_no_significant_drop": not v2.significant_loss(newword_o),
    }
    result["passed"] = all(result.values())
    return result


def check_committed(root):
    root = Path(root)
    for path in COMMITTED:
        if v2.git(root, "ls-files", "--error-unmatch", path).returncode:
            raise SystemExit(f"not committed: {path}")
        if v2.git(root, "diff", "--quiet", "HEAD", "--", path).returncode:
            raise SystemExit(f"differs from the committed version: {path}")
    text = (root / PLAN).read_text(encoding="utf-8")
    for name in (COLLOQ_R2, PUBLIC_R2, NEWWORD_R2, "colloq-c40", "rs-p05"):
        if name not in text:
            raise SystemExit(f"{PLAN} does not name {name}")
    return {
        "path": PLAN,
        "commit": v2.git(root, "log", "-1", "--format=%H", "--", PLAN).stdout.strip(),
        "head": v2.git(root, "rev-parse", "HEAD").stdout.strip(),
    }


def check_identities(root, descriptive=True):
    root = Path(root)
    files = dict(SHA256)
    if descriptive:
        files.update({m["checkpoint"]: m["sha256"] for m in DESCRIPTIVE_MODELS.values()})
    for path, expected in files.items():
        if file_sha(root / path) != expected:
            raise SystemExit(f"SHA256 differs from the plan: {path}")


def generate_one(root, spec):
    root = Path(root)
    checkpoint = root / ALL_MODELS[spec["model"]]["checkpoint"]
    contexts = Path(spec["contexts"]) if spec.get("contexts") else None
    return pg.run(
        checkpoint,
        root / v2.TOKENIZER,
        root / v2.READINGS,
        root / spec["frozen"],
        root / spec["out"],
        v2.MODE,
        v2.BEAM,
        v2.TOPK,
        checkpoint,
        spec["device"],
        split=spec["split"],
        contexts=contexts,
        confirmation=spec.get("plan"),
    )


def _run_tasks(root, tasks, device_spec="cuda"):
    pending = [t for t in tasks if not (root / t["out"] / "meta.json").exists()]
    if not pending:
        return
    devices = [d.strip() for d in device_spec.split(",") if d.strip()] or ["cuda"]
    if len(devices) == 1 or len(pending) == 1:
        dev = devices[0]
        for spec in pending:
            generate_one(root, {**spec, "device": dev})
        return
    dev_queue = queue.Queue()
    for dev in devices:
        dev_queue.put(dev)

    def _run_subprocess(spec):
        dev = dev_queue.get()
        try:
            payload = json.dumps({**spec, "device": dev}, ensure_ascii=False)
            done = subprocess.run(
                [sys.executable, "-I", "-X", "utf8", str(root / SCRIPT), "--worker", payload],
                check=False,
            )
            if done.returncode:
                raise RuntimeError(f"worker failed ({done.returncode}) for {spec['out']} on {dev}")
        finally:
            dev_queue.put(dev)

    with ThreadPoolExecutor(max_workers=min(len(devices), len(pending))) as pool:
        futures = [pool.submit(_run_subprocess, spec) for spec in pending]
        for fut in futures:
            fut.result()


def _newword_stats(rows, records, lam):
    if not rows:
        return None
    n = len(rows)
    return {
        "inputs": n,
        "clusters": len({records[r["id"]]["cluster"] for r in rows}),
        "gen_top1": 100 * sum(N.top1(r, records[r["id"]], 0) for r in rows) / n,
        "rescored_top1": 100 * sum(N.top1(r, records[r["id"]], lam) for r in rows) / n,
        "newword_hit": 100 * sum(N.word_hit(r, records[r["id"]], lam) for r in rows) / n,
    }


def _newword_paired(base, new, records, lam, metric=N.top1, include_cluster_ids=False):
    b_map = {(r["id"], r["input"]): r for r in base}
    shared = []
    cluster_deltas = Counter()
    for r in new:
        o = b_map.get((r["id"], r["input"]))
        if o is None:
            continue
        rec = records[r["id"]]
        d = int(metric(r, rec, lam)) - int(metric(o, rec, lam))
        cluster_deltas[rec["cluster"]] += d
        shared.append((o, r, rec))
    res = N.paired(base, new, records, lam, metric)
    res["baseline_rate"] = (
        100 * sum(metric(o, rec, lam) for o, _, rec in shared) / len(shared) if shared else 0.0
    )
    res["candidate_rate"] = (
        100 * sum(metric(r, rec, lam) for _, r, rec in shared) / len(shared) if shared else 0.0
    )
    if include_cluster_ids:
        res["gained_cluster_ids"] = sorted(cid for cid, d in cluster_deltas.items() if d > 0)
        res["lost_cluster_ids"] = sorted(cid for cid, d in cluster_deltas.items() if d < 0)
    return res


def _pinyin_paired(base, new, lam):
    b_map = {(r["id"], r["input"]): r for r in base}
    shared = [(b_map[(r["id"], r["input"])], r) for r in new if (r["id"], r["input"]) in b_map]
    res = pg.sign_flip(base, new, lam, lam)
    res["clusters"] = len({r["id"] for _, r in shared})
    res["baseline_top1"] = 100 * sum(pg.hit(o, lam) for o, _ in shared) / len(shared) if shared else 0.0
    res["candidate_top1"] = 100 * sum(pg.hit(r, lam) for _, r in shared) / len(shared) if shared else 0.0
    return res


def _pinyin_table(rows, lam):
    out = pg.table(rows, lam)
    for kind in ("all",) + pg.KINDS:
        if kind not in out:
            continue
        part = [r for r in rows if kind == "all" or r["kind"] == kind]
        out[kind]["rescored_top3"] = 100 * sum(pg.hit(r, lam, 3) for r in part) / len(part)
    return out


def _newword_filter(rows, records, subsets, cls=None, kind=None):
    return [
        r for r in rows
        if records[r["id"]]["subset"] in subsets
        and (cls is None or records[r["id"]]["slots"][0]["class"] == cls)
        and (kind is None or r["kind"] == kind)
    ]


def summarize_newword_descriptive(runs, records, lam):
    models = [m for m in ("c40", "nw-ctrl", "rs-p05", "rs-p05-s2") if m in runs]
    by_subset, by_class, by_kind = {}, {}, {}
    for m in models:
        rows = runs[m]
        by_subset[m] = {g: _newword_stats(_newword_filter(rows, records, ss), records, lam)
                        for g, ss in SUBSETS.items()}
        by_class[m] = {
            g: {
                cls: st
                for cls in CLASSES
                if (st := _newword_stats(_newword_filter(rows, records, ss, cls=cls), records, lam)) is not None
            }
            for g, ss in SUBSETS.items()
        }
        by_kind[m] = {
            g: {
                k: st
                for k in pg.KINDS
                if (st := _newword_stats(_newword_filter(rows, records, ss, kind=k), records, lam)) is not None
            }
            for g, ss in SUBSETS.items()
        }

    paired = {}
    for base_name in ("c40", "nw-ctrl"):
        if base_name not in runs:
            continue
        paired_base = {}
        for m in models:
            if m == base_name:
                continue
            model_out = {"by_subset": {}, "by_class": {}, "by_kind": {}}
            for g, ss in SUBSETS.items():
                b_rows = _newword_filter(runs[base_name], records, ss)
                n_rows = _newword_filter(runs[m], records, ss)
                model_out["by_subset"][g] = {
                    "top1": _newword_paired(b_rows, n_rows, records, lam, N.top1),
                    "word_hit": _newword_paired(b_rows, n_rows, records, lam, N.word_hit),
                }
            for g in ("b", "a"):
                ss = SUBSETS[g]
                model_out["by_class"][g] = {}
                for cls in CLASSES:
                    b_rows = _newword_filter(runs[base_name], records, ss, cls=cls)
                    n_rows = _newword_filter(runs[m], records, ss, cls=cls)
                    if b_rows and n_rows:
                        model_out["by_class"][g][cls] = {
                            "top1": _newword_paired(b_rows, n_rows, records, lam, N.top1),
                            "word_hit": _newword_paired(b_rows, n_rows, records, lam, N.word_hit),
                        }
                model_out["by_kind"][g] = {}
                for k in pg.KINDS:
                    b_rows = _newword_filter(runs[base_name], records, ss, kind=k)
                    n_rows = _newword_filter(runs[m], records, ss, kind=k)
                    if b_rows and n_rows:
                        model_out["by_kind"][g][k] = {
                            "top1": _newword_paired(b_rows, n_rows, records, lam, N.top1),
                            "word_hit": _newword_paired(b_rows, n_rows, records, lam, N.word_hit),
                        }
            paired_base[m] = model_out
        paired[f"vs_{base_name}"] = paired_base
    return {"by_subset": by_subset, "by_class": by_class, "by_kind": by_kind, "paired": paired}


def summarize_pinyin_descriptive(runs, lam):
    models = [m for m in ("c40", "nw-ctrl", "rs-p05", "rs-p05-s2") if m in runs]
    tables = {m: _pinyin_table(runs[m], lam) for m in models}
    paired = {}
    for base_name in ("c40", "nw-ctrl"):
        if base_name not in runs:
            continue
        p_out = {}
        for m in models:
            if m == base_name:
                continue
            p_out[m] = {
                k: _pinyin_paired(
                    [r for r in runs[base_name] if k == "all" or r["kind"] == k],
                    [r for r in runs[m] if k == "all" or r["kind"] == k],
                    lam,
                )
                for k in ("all",) + pg.KINDS
            }
        paired[f"vs_{base_name}"] = p_out
    return {"table": tables, "paired": paired}


def _strip_newword_records(root, frozen_rel, split):
    return {
        r["id"]: {
            "id": r["id"],
            "subset": r["subset"],
            "cluster": r["cluster"],
            "slots": [
                {"start": s["start"], "end": s["end"], "word": s["word"], "class": s["class"]} for s in r["slots"]
            ],
        }
        for r in pg.read_jsonl(root / frozen_rel / f"{split}.jsonl")
    }


def run(root, device="cuda", preflight_only=False, descriptive=True):
    root = Path(root)
    check_identities(root, descriptive=descriptive)
    plan = check_committed(root)
    ledger = root / BASE / "consumption.json"
    record = json.loads(ledger.read_text("utf-8")) if ledger.exists() else {
        "benchmarks": [f"{NEWWORD_R2} test", f"{COLLOQ_R2} test", f"{PUBLIC_R2} test"],
        "candidate": "rs-p05",
        "baseline": "colloq-c40",
        "attempts": [],
    }
    if any(a["status"] == "finished" for a in record["attempts"]):
        raise SystemExit("the rs-p05 newword-reuse confirmation already finished; it is not rerun")

    (root / BASE).mkdir(parents=True, exist_ok=True)
    out = root / BASE / f"run-{len(list((root / BASE).glob('run-*'))) + 1:02d}"
    out.mkdir()
    rel_out = out.relative_to(root).as_posix()

    preflight_tasks = [
        {
            "model": "rs-p05",
            "frozen": NEWWORD_R1_FROZEN,
            "out": f"{rel_out}/preflight-newword-development",
            "split": "development",
            "contexts": None,
            "plan": None,
        },
        {
            "model": "rs-p05",
            "frozen": COLLOQ_R1_FROZEN,
            "out": f"{rel_out}/preflight-colloq-development",
            "split": "development",
            "contexts": None,
            "plan": None,
        },
    ]
    _run_tasks(root, preflight_tasks, device)

    nw_check = v2.preflight_check(
        pg.read_jsonl(root / JUDGED_NEWWORD / "rows.jsonl"),
        pg.read_jsonl(out / "preflight-newword-development/rows.jsonl"),
    )
    colloq_check = v2.preflight_check(
        pg.read_jsonl(root / JUDGED_COLLOQ / "rows.jsonl"),
        pg.read_jsonl(out / "preflight-colloq-development/rows.jsonl"),
    )
    preflight = {
        "newword_development": nw_check,
        "colloq_development": colloq_check,
        "passed": nw_check["passed"] and colloq_check["passed"],
    }
    (out / "preflight.json").write_text(json.dumps(preflight, indent=1) + "\n", encoding="utf-8")
    if not preflight["passed"]:
        raise SystemExit(f"preflight failed ({preflight}); test not opened")
    if preflight_only:
        return {"preflight": preflight, "directory": str(out)}

    attempt = {
        "directory": out.name,
        "plan": plan,
        "status": "opened",
        "opened_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    record["attempts"].append(attempt)
    ledger.write_text(json.dumps(record, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    sys.path.insert(0, str(root / "scripts/zh/benchmarks"))
    import contexts_pinyin_ime_zh as C  # noqa: E402

    pub_test_ctx = out / "public-r2-test-contexts.jsonl"
    pub_test_ctx.write_text(C.build(root / PUBLIC_R2_FROZEN, "test"), encoding="utf-8")
    nw_test_ctx = root / NEWWORD_R2_FROZEN / "test-contexts.jsonl"
    col_test_ctx = root / COLLOQ_R2_FROZEN / "test-contexts.jsonl"

    core_tasks = []
    for model in ("c40", "rs-p05"):
        core_tasks.extend([
            {
                "model": model,
                "frozen": NEWWORD_R2_FROZEN,
                "out": f"{rel_out}/{model}-newword-test",
                "split": "test",
                "contexts": str(nw_test_ctx),
                "plan": plan,
            },
            {
                "model": model,
                "frozen": COLLOQ_R2_FROZEN,
                "out": f"{rel_out}/{model}-colloq-r2-test",
                "split": "test",
                "contexts": str(col_test_ctx),
                "plan": plan,
            },
            {
                "model": model,
                "frozen": PUBLIC_R2_FROZEN,
                "out": f"{rel_out}/{model}-public-r2-test",
                "split": "test",
                "contexts": str(pub_test_ctx),
                "plan": plan,
            },
        ])
    _run_tasks(root, core_tasks, device)

    lam = v2.LAMBDA
    nw_records = _strip_newword_records(root, NEWWORD_R2_FROZEN, "test")
    nw_c40 = pg.read_jsonl(out / "c40-newword-test/rows.jsonl")
    nw_rs = pg.read_jsonl(out / "rs-p05-newword-test/rows.jsonl")
    col_c40 = pg.read_jsonl(out / "c40-colloq-r2-test/rows.jsonl")
    col_rs = pg.read_jsonl(out / "rs-p05-colloq-r2-test/rows.jsonl")
    pub_c40 = pg.read_jsonl(out / "c40-public-r2-test/rows.jsonl")
    pub_rs = pg.read_jsonl(out / "rs-p05-public-r2-test/rows.jsonl")

    h1 = _newword_paired(
        _newword_filter(nw_c40, nw_records, ("b",)),
        _newword_filter(nw_rs, nw_records, ("b",)),
        nw_records,
        lam,
        N.top1,
        include_cluster_ids=True,
    )
    guard_colloq = _pinyin_paired(col_c40, col_rs, lam)
    guard_public = _pinyin_paired(pub_c40, pub_rs, lam)
    guard_nw_o = _newword_paired(
        _newword_filter(nw_c40, nw_records, ("o",)),
        _newword_filter(nw_rs, nw_records, ("o",)),
        nw_records,
        lam,
        N.top1,
    )

    result = {
        "candidate": "rs-p05",
        "baseline": "colloq-c40 (vimeml-zh-v2-20m)",
        "plan": plan,
        "settings": {"mode": v2.MODE, "beam": v2.BEAM, "topk": v2.TOPK, "lambda": lam, "prior": "self"},
        "decision": decide(h1, guard_colloq, guard_public, guard_nw_o),
        "h1": h1,
        "guards": {
            "colloq_r2": guard_colloq,
            "public_r2": guard_public,
            "newword_o": guard_nw_o,
        },
        "table": {
            "newword": {
                m: {g: _newword_stats(_newword_filter(rs, nw_records, ss), nw_records, lam)
                    for g, ss in SUBSETS.items()}
                for m, rs in (("c40", nw_c40), ("rs-p05", nw_rs))
            },
            "colloq_r2": {"c40": _pinyin_table(col_c40, lam), "rs-p05": _pinyin_table(col_rs, lam)},
            "public_r2": {"c40": _pinyin_table(pub_c40, lam), "rs-p05": _pinyin_table(pub_rs, lam)},
        },
    }
    (out / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    attempt.update(
        status="finished",
        summary_sha256=file_sha(out / "summary.json"),
        passed=result["decision"]["passed"],
    )
    ledger.write_text(json.dumps(record, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    if descriptive:
        desc_tasks = []
        for model in ("nw-ctrl", "rs-p05-s2"):
            desc_tasks.extend([
                {
                    "model": model,
                    "frozen": NEWWORD_R2_FROZEN,
                    "out": f"{rel_out}/{model}-newword-test",
                    "split": "test",
                    "contexts": str(nw_test_ctx),
                    "plan": plan,
                },
                {
                    "model": model,
                    "frozen": COLLOQ_R2_FROZEN,
                    "out": f"{rel_out}/{model}-colloq-r2-test",
                    "split": "test",
                    "contexts": str(col_test_ctx),
                    "plan": plan,
                },
                {
                    "model": model,
                    "frozen": PUBLIC_R2_FROZEN,
                    "out": f"{rel_out}/{model}-public-r2-test",
                    "split": "test",
                    "contexts": str(pub_test_ctx),
                    "plan": plan,
                },
            ])
        for model in ("c40", "nw-ctrl", "rs-p05", "rs-p05-s2"):
            desc_tasks.extend([
                {
                    "model": model,
                    "frozen": COLLOQ_R2_FROZEN,
                    "out": f"{rel_out}/{model}-colloq-r2-development",
                    "split": "development",
                    "contexts": None,
                    "plan": None,
                },
                {
                    "model": model,
                    "frozen": PUBLIC_R2_FROZEN,
                    "out": f"{rel_out}/{model}-public-r2-development",
                    "split": "development",
                    "contexts": None,
                    "plan": None,
                },
            ])
        _run_tasks(root, desc_tasks, device)

        models_all = ("c40", "nw-ctrl", "rs-p05", "rs-p05-s2")
        desc = {
            "newword_test": summarize_newword_descriptive(
                {m: pg.read_jsonl(out / f"{m}-newword-test/rows.jsonl") for m in models_all},
                nw_records,
                lam,
            ),
            "colloq_r2_test": summarize_pinyin_descriptive(
                {m: pg.read_jsonl(out / f"{m}-colloq-r2-test/rows.jsonl") for m in models_all},
                lam,
            ),
            "public_r2_test": summarize_pinyin_descriptive(
                {m: pg.read_jsonl(out / f"{m}-public-r2-test/rows.jsonl") for m in models_all},
                lam,
            ),
            "colloq_r2_development": summarize_pinyin_descriptive(
                {m: pg.read_jsonl(out / f"{m}-colloq-r2-development/rows.jsonl") for m in models_all},
                lam,
            ),
            "public_r2_development": summarize_pinyin_descriptive(
                {m: pg.read_jsonl(out / f"{m}-public-r2-development/rows.jsonl") for m in models_all},
                lam,
            ),
        }
        (out / "descriptive.json").write_text(json.dumps(desc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    return result
