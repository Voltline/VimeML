"""Preregistered single-shot online policy confirmation for v3_s7_b12to8_g4 vs v3_s7_b12_g4.

Plan: docs/zh-CN/zh/benchmarks/confirmation-zh-v3-b12to8-plan.md (mirrored in docs/zh/benchmarks/).
Frozen weights: vimeml-zh-v3-20m (w6_m9_d384_s2). Opens ime-pinyin-zh-colloq-v1-r2 test ONLY
(fourth opening), reusing SHA256-locked per-item online rows from prior confirmations.
"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import queue
import subprocess
import sys
import time

from vimeml.benchmarks import pinyin_gen_zh as pg
from vimeml.benchmarks import zh_inc_kl_r2_confirm as inc
from vimeml.benchmarks import zh_v2_confirm as v2
from vimeml.benchmarks import zh_v3_20m_confirm as v3m
from vimeml.deployment import zh_inc_search as zis
from vimeml.training.data import file_sha

PLAN = "docs/zh-CN/zh/benchmarks/confirmation-zh-v3-b12to8-plan.md"
EN_PLAN = "docs/zh/benchmarks/confirmation-zh-v3-b12to8-plan.md"
SCRIPT = "scripts/zh/benchmarks/confirm_zh_v3_b12to8.py"
BASE = "outputs/benchmarks/zh-v3-b12to8-confirmation"

COLLOQ_R2_FROZEN = v3m.COLLOQ_R2_FROZEN
COLLOQ_R2 = v3m.COLLOQ_R2
V3_BUNDLE = v3m.V3_BUNDLE
V3_FIXTURES = v3m.V3_FIXTURES
V3_RUN = "outputs/benchmarks/zh-v3-20m-confirmation/run-01"
INC_RUN = v3m.INC_RUN

ALPHA = 0.05
ROWS_REDUCTION_MIN_PCT = 20.0
TOP1_MARGIN_VS_B12G4_PTS = -0.50
CONT_ID_EXPECTED = 37
CANDIDATE_POLICY = "v3_s7_b12to8_g4"
BASELINE_POLICY = "v3_s7_b12_g4"

MODELS = {
    "v3-s2": v3m.MODELS["v3-s2"],
}
DESCRIPTIVE_MODELS = {
    "v3-s1": v3m.DESCRIPTIVE_MODELS["v3-s1"],
}
ALL_MODELS = {**MODELS, **DESCRIPTIVE_MODELS}

REUSED_ROWS = {
    "v3_s2_g4_colloq_r2_test": f"{V3_RUN}/online-v3-s2-s7-b12-g4-colloq-r2-test/rows.jsonl",
    "v3_s2_s7_colloq_r2_test": f"{V3_RUN}/online-v3-s2-cons-s7-colloq-r2-test/rows.jsonl",
    "v3_s1_g4_colloq_r2_test": f"{V3_RUN}/online-v3-s1-s7-b12-g4-colloq-r2-test/rows.jsonl",
    "online_rs_s7_colloq_r2_test": f"{INC_RUN}/online-rsp05-cons-s7-colloq-r2-test/rows.jsonl",
    "online_inc_s7_colloq_r2_test": f"{INC_RUN}/online-inc-kl-r2-cons-s7-colloq-r2-test/rows.jsonl",
}

SHA256 = {
    v2.TOKENIZER: inc.SHA256[v2.TOKENIZER],
    v2.READINGS: inc.SHA256[v2.READINGS],
    f"{COLLOQ_R2_FROZEN}/manifest.json": inc.SHA256[f"{COLLOQ_R2_FROZEN}/manifest.json"],
    f"{COLLOQ_R2_FROZEN}/test-contexts.jsonl": inc.SHA256[f"{COLLOQ_R2_FROZEN}/test-contexts.jsonl"],
    MODELS["v3-s2"]["checkpoint"]: MODELS["v3-s2"]["sha256"],
    f"{V3_BUNDLE}/manifest.json": v3m.SHA256[f"{V3_BUNDLE}/manifest.json"],
    f"{V3_BUNDLE}/weights.pt": v3m.SHA256[f"{V3_BUNDLE}/weights.pt"],
    f"{V3_BUNDLE}/config.json": v3m.SHA256[f"{V3_BUNDLE}/config.json"],
    f"{V3_FIXTURES}/meta.json": v3m.SHA256[f"{V3_FIXTURES}/meta.json"],
    f"{V3_FIXTURES}/trajectories.jsonl": v3m.SHA256[f"{V3_FIXTURES}/trajectories.jsonl"],
    f"{V3_FIXTURES}/backspace_cases.jsonl": v3m.SHA256[f"{V3_FIXTURES}/backspace_cases.jsonl"],
    f"{V3_RUN}/summary.json": "ae35792452a04fb9297f4121dd8bd9ca7ba079229835fe20a085c788d5c62323",
    REUSED_ROWS["v3_s2_g4_colloq_r2_test"]: "7abe1462099df6d4e4647e51dba850d5aa0b40a2701719c70354138f01cf29b6",
    REUSED_ROWS["v3_s2_s7_colloq_r2_test"]: "6c09d4e50cea50ffe00dbba6ca2a0882c2e18eb5ee26d8d18f7d31b79001c8e4",
    REUSED_ROWS["v3_s1_g4_colloq_r2_test"]: "3540a14ad4b63470e403e6fa5cb2df6ff99be40aa1d2bd41bf07f26faa6d9b9c",
    f"{INC_RUN}/summary.json": v3m.SHA256[f"{INC_RUN}/summary.json"],
    REUSED_ROWS["online_rs_s7_colloq_r2_test"]: v3m.SHA256[REUSED_ROWS["online_rs_s7_colloq_r2_test"]],
    REUSED_ROWS["online_inc_s7_colloq_r2_test"]: v3m.SHA256[REUSED_ROWS["online_inc_s7_colloq_r2_test"]],
}

COMMITTED = (
    PLAN,
    EN_PLAN,
    SCRIPT,
    "src/vimeml/benchmarks/zh_v3_b12to8_confirm.py",
    "src/vimeml/benchmarks/zh_v3_20m_confirm.py",
    "src/vimeml/benchmarks/zh_inc_kl_r2_confirm.py",
    "src/vimeml/deployment/zh_inc_search.py",
    "src/vimeml/deployment/zh_search.py",
    "src/vimeml/deployment/zh_torch_backend.py",
    "src/vimeml/benchmarks/pinyin_gen_zh.py",
    "src/vimeml/benchmarks/zh13_lm_scores.py",
    "src/vimeml/training/model_zh_v3.py",
)


def rows_reduction_pct(base_mean_rows: float, cand_mean_rows: float) -> float:
    if base_mean_rows <= 0.0:
        return 0.0
    return round(100.0 * (base_mean_rows - cand_mean_rows) / base_mean_rows, 4)


def online_top1_paired_with_clusters(base_rows, cand_rows):
    out = inc.online_top1_paired(base_rows, cand_rows)
    cluster_deltas = Counter()
    for b, c in zip(base_rows, cand_rows):
        cluster_deltas[b["id"]] += int(c["final_hit"]) - int(b["final_hit"])
    out["gained_cluster_ids"] = sorted(cid for cid, d in cluster_deltas.items() if d > 0)
    out["lost_cluster_ids"] = sorted(cid for cid, d in cluster_deltas.items() if d < 0)
    return out


def decide(
    rows_red_pct: float,
    h1b_flips_vs_rs,
    g1_top1_vs_b12g4,
    g2_flips_vs_b12g4,
    g3_top1_vs_rs,
):
    def _flip_increase(comp):
        return comp["net_flips"] > 0 and comp["p"] < ALPHA

    result = {
        "h1a_rows_reduced_ge_20pct_vs_b12g4": bool(rows_red_pct >= ROWS_REDUCTION_MIN_PCT),
        "h1b_flips_reduced_vs_rs_p05": bool(h1b_flips_vs_rs["net_flips"] < 0 and h1b_flips_vs_rs["p"] < ALPHA),
        "g1a_top1_no_drop_vs_b12g4": not v2.significant_loss(g1_top1_vs_b12g4),
        "g1b_top1_margin_vs_b12g4": bool(g1_top1_vs_b12g4["diff"] >= TOP1_MARGIN_VS_B12G4_PTS),
        "g2_flips_no_increase_vs_b12g4": not _flip_increase(g2_flips_vs_b12g4),
        "g3_top1_no_drop_vs_rs_p05": not v2.significant_loss(g3_top1_vs_rs),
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
    for name in (COLLOQ_R2, "w6_m9_d384_s2", CANDIDATE_POLICY, BASELINE_POLICY, "rs-p05"):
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
        full = root / path
        if not full.exists():
            raise SystemExit(f"missing registered file: {path}")
        actual = file_sha(full)
        if actual != expected:
            raise SystemExit(f"SHA256 differs from the plan: {path} (got {actual}, expected {expected})")


def _run_b12to8_dev_probe(root):
    """Check v3_s7_b12to8_g4 rows reduction and SnapshotStackDecoder backspace self-consistency."""
    from vimeml.deployment import zh_search as zs
    from vimeml.deployment import zh_v3_coreml
    from vimeml.deployment.zh_torch_backend import ModelBatchBackend
    from vimeml.posttraining.zh_readings import ReadingTable

    root = Path(root)
    lm = zh_v3_coreml.BundleLMZhV3(root / V3_BUNDLE)
    model, sp = lm.model.float().eval(), lm.processor
    cont_id = zis.resolve_cont_id(sp)
    if cont_id != CONT_ID_EXPECTED:
        raise SystemExit(f"Expected CONT_ID={CONT_ID_EXPECTED}, got {cont_id}")
    backend = ModelBatchBackend(model, "cpu")
    table = ReadingTable(str(root / v2.READINGS))
    index = zs.Index(sp, table)
    char_map, _, valid_syls, valid_inits = zis.build_char_spellings_map(table)

    pol_base = zis.named_policy(BASELINE_POLICY)
    pol_cand = zis.named_policy(CANDIDATE_POLICY)

    traj_checked = 0
    base_rows_sum = 0
    cand_rows_sum = 0
    for row in pg.read_jsonl(root / V3_FIXTURES / "trajectories.jsonl"):
        if row["policy"] != BASELINE_POLICY:
            continue
        dec_b = zis.TrajectoryDecoder(
            backend, sp, index, pol_base, row["context"], char_map, valid_syls, valid_inits, cont_id=cont_id
        )
        dec_c = zis.TrajectoryDecoder(
            backend, sp, index, pol_cand, row["context"], char_map, valid_syls, valid_inits, cont_id=cont_id
        )
        for st in row["steps"]:
            _, sb = dec_b.step(st["keys"])
            _, sc = dec_c.step(st["keys"])
            base_rows_sum += int(sb["decode_rows"])
            cand_rows_sum += int(sc["decode_rows"])
        traj_checked += 1

    red_pct = rows_reduction_pct(float(base_rows_sum), float(cand_rows_sum))

    bs_checked = bs_failed = 0
    for row in pg.read_jsonl(root / V3_FIXTURES / "backspace_cases.jsonl"):
        if row["policy"] != BASELINE_POLICY:
            continue
        inner = zis.TrajectoryDecoder(
            backend, sp, index, pol_cand, row["context"], char_map, valid_syls, valid_inits, cont_id=cont_id
        )
        dec = zis.SnapshotStackDecoder(inner)
        stack_keys: list[str] = []
        ok = True
        for st in row["sequence"]:
            k = st["keys"]
            while stack_keys and len(stack_keys[-1]) >= len(k):
                stack_keys.pop()
            stack_keys.append(k)
            pred, _ = dec.step_to(k)
            fresh = zis.TrajectoryDecoder(
                backend, sp, index, pol_cand, row["context"], char_map, valid_syls, valid_inits, cont_id=cont_id
            )
            fpred = ""
            for sk in stack_keys:
                fpred, _ = fresh.step(sk)
            if pred != fpred:
                ok = False
        bs_checked += 1
        if not ok:
            bs_failed += 1

    passed = (
        cont_id == CONT_ID_EXPECTED
        and traj_checked == 36
        and red_pct >= ROWS_REDUCTION_MIN_PCT
        and bs_checked == 10
        and bs_failed == 0
    )
    return {
        "cont_id": cont_id,
        "trajectories_checked": traj_checked,
        "base_decode_rows": base_rows_sum,
        "cand_decode_rows": cand_rows_sum,
        "rows_reduction_pct": red_pct,
        "backspace_checked": bs_checked,
        "backspace_failed": bs_failed,
        "passed": passed,
    }


def run_worker(root, spec):
    root = Path(root)
    if spec["task"] != "online":
        raise ValueError(f"Unknown worker task: {spec['task']}")
    v3m._run_online_shard_worker(root, spec)


def _dispatch(root, tasks, device_spec="cuda"):
    pending = [t for t in tasks if not (root / t["out"] / "meta.json").exists()]
    if not pending:
        return
    devices = [d.strip() for d in device_spec.split(",") if d.strip()] or ["cuda"]
    if len(devices) == 1 or len(pending) == 1:
        dev = devices[0]
        for spec in pending:
            run_worker(root, {**spec, "device": dev})
        return
    dev_queue = queue.Queue()
    for dev in devices:
        dev_queue.put(dev)

    def _exec(spec):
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
        futs = [pool.submit(_exec, spec) for spec in pending]
        for f in futs:
            f.result()


def _rescore_skip_stats(rows):
    total_steps = sum(int(r.get("steps", 0)) for r in rows)
    total_calls = sum(int(r.get("rescore_calls", 0)) for r in rows)
    return {
        "steps": total_steps,
        "rescore_calls": total_calls,
        "skip_rate_pct": round(100.0 * (1.0 - total_calls / max(1, total_steps)), 2),
    }


def _per_kind_online_compare(base_rows, cand_rows):
    out = {}
    for kind in pg.KINDS:
        b = [r for r in base_rows if r["kind"] == kind]
        c = [r for r in cand_rows if r["kind"] == kind]
        if not b:
            continue
        out[kind] = {
            "top1": inc.online_top1_paired(b, c),
            "flips_c1": inc.online_flips_paired(b, c),
        }
    return out


def run(root, device="cuda", preflight_only=False, descriptive=True):
    root = Path(root)
    check_identities(root, descriptive=descriptive)
    plan = check_committed(root)
    ledger = root / BASE / "consumption.json"
    record = json.loads(ledger.read_text(encoding="utf-8")) if ledger.exists() else {
        "benchmarks": [
            f"{COLLOQ_R2} test (fourth opening; policy only)",
        ],
        "candidate": f"w6_m9_d384_s2 + {CANDIDATE_POLICY}",
        "baseline": f"w6_m9_d384_s2 + {BASELINE_POLICY} / rs-p05 (cons_s7)",
        "attempts": [],
    }
    if any(a["status"] == "finished" for a in record["attempts"]):
        raise SystemExit("the v3_s7_b12to8_g4 confirmation already finished; it is not rerun")

    (root / BASE).mkdir(parents=True, exist_ok=True)
    out = root / BASE / f"run-{len(list((root / BASE).glob('run-*'))) + 1:02d}"
    out.mkdir()
    rel_out = out.relative_to(root).as_posix()

    # Step 1: Preflight (development + golden fixtures only; test remains closed).
    golden = v3m._run_golden_fixture_check(root)
    dev_probe = _run_b12to8_dev_probe(root)
    preflight = {
        "golden_incremental_tail_beam_0": golden,
        "b12to8_dev_probe": dev_probe,
        "reused_rows_sha256": {k: SHA256[v] for k, v in REUSED_ROWS.items()},
        "passed": bool(golden["passed"] and dev_probe["passed"]),
    }
    (out / "preflight.json").write_text(json.dumps(preflight, indent=1) + "\n", encoding="utf-8")
    if not preflight["passed"]:
        raise SystemExit(f"preflight failed ({preflight}); test not opened")
    if preflight_only:
        return {"preflight": preflight, "directory": str(out)}

    # Step 2: Record consumption before opening colloq-r2 test.
    attempt = {
        "directory": out.name,
        "plan": plan,
        "status": "opened",
        "opened_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    record["attempts"].append(attempt)
    ledger.write_text(json.dumps(record, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    col_test_ctx = root / COLLOQ_R2_FROZEN / "test-contexts.jsonl"
    devices = [d.strip() for d in device.split(",") if d.strip()] or ["cuda"]
    n_shards = max(1, len(devices))
    cand_label = "online-v3-s2-s7-b12to8-g4-colloq-r2-test"
    core_tasks = [
        {
            "task": "online",
            "model": "v3-s2",
            "policy": CANDIDATE_POLICY,
            "frozen": COLLOQ_R2_FROZEN,
            "split": "test",
            "contexts": str(col_test_ctx),
            "plan": plan,
            "shard": [si, n_shards],
            "out": f"{rel_out}/{cand_label}-s{si}",
        }
        for si in range(n_shards)
    ]
    _dispatch(root, core_tasks, device)

    on_cand_rows, on_cand_meta = inc._merge_online_shards(
        root, [f"{rel_out}/{cand_label}-s{si}" for si in range(n_shards)], f"{rel_out}/{cand_label}"
    )
    on_base_rows = pg.read_jsonl(root / REUSED_ROWS["v3_s2_g4_colloq_r2_test"])
    on_s7_rows = pg.read_jsonl(root / REUSED_ROWS["v3_s2_s7_colloq_r2_test"])
    on_rs_rows = pg.read_jsonl(root / REUSED_ROWS["online_rs_s7_colloq_r2_test"])
    on_inc_rows = pg.read_jsonl(root / REUSED_ROWS["online_inc_s7_colloq_r2_test"])

    base_table = inc.online_summary_table(on_base_rows)
    cand_table = on_cand_meta["table"]
    mean_rows_base = base_table["all"]["mean_rows_key"]
    mean_rows_cand = cand_table["all"]["mean_rows_key"]
    red_pct = rows_reduction_pct(mean_rows_base, mean_rows_cand)

    h1b_flips = inc.online_flips_paired(on_rs_rows, on_cand_rows, include_cluster_ids=True)
    g1_top1 = online_top1_paired_with_clusters(on_base_rows, on_cand_rows)
    g2_flips = inc.online_flips_paired(on_base_rows, on_cand_rows, include_cluster_ids=True)
    g3_top1 = inc.online_top1_paired(on_rs_rows, on_cand_rows)
    decision = decide(red_pct, h1b_flips, g1_top1, g2_flips, g3_top1)

    result = {
        "candidate": f"w6_m9_d384_s2 + {CANDIDATE_POLICY}",
        "baseline": f"w6_m9_d384_s2 + {BASELINE_POLICY} / rs-p05 (cons_s7)",
        "plan": plan,
        "opening": "fourth opening of ime-pinyin-zh-colloq-v1-r2 test only (policy change under frozen weights)",
        "settings": {
            "candidate_policy": CANDIDATE_POLICY,
            "baseline_policy": BASELINE_POLICY,
            "tail_beam": zis.named_policy(CANDIDATE_POLICY).tail_beam,
            "beam": zis.named_policy(CANDIDATE_POLICY).beam,
            "cont_id": CONT_ID_EXPECTED,
            "rows_reduction_min_pct": ROWS_REDUCTION_MIN_PCT,
            "top1_margin_pts_vs_b12g4": TOP1_MARGIN_VS_B12G4_PTS,
            "candidate_rescore": _rescore_skip_stats(on_cand_rows),
            "baseline_rescore": _rescore_skip_stats(on_base_rows),
        },
        "decision": decision,
        "h1": {
            "h1a_rows_reduction_vs_b12g4": {
                "baseline_mean_rows_key": mean_rows_base,
                "candidate_mean_rows_key": mean_rows_cand,
                "reduction_pct": red_pct,
                "min_required_pct": ROWS_REDUCTION_MIN_PCT,
            },
            "h1b_flips_vs_rs_p05": h1b_flips,
        },
        "guards": {
            "g1_top1_vs_b12g4": g1_top1,
            "g2_flips_vs_b12g4": g2_flips,
            "g3_top1_vs_rs_p05": g3_top1,
        },
        "table": {
            "online_colloq_r2_test": {
                "rs-p05_cons_s7": inc.online_summary_table(on_rs_rows),
                "inc-kl-r2_cons_s7": inc.online_summary_table(on_inc_rows),
                "v3-s2_cons_s7": inc.online_summary_table(on_s7_rows),
                "v3-s2_s7_b12_g4": base_table,
                "v3-s2_s7_b12to8_g4": cand_table,
            },
        },
    }
    (out / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    attempt.update(
        status="finished",
        summary_sha256=file_sha(out / "summary.json"),
        passed=decision["passed"],
    )
    ledger.write_text(json.dumps(record, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    if descriptive:
        s1_label = "online-v3-s1-s7-b12to8-g4-colloq-r2-test"
        desc_tasks = [
            {
                "task": "online",
                "model": "v3-s1",
                "policy": CANDIDATE_POLICY,
                "frozen": COLLOQ_R2_FROZEN,
                "split": "test",
                "contexts": str(col_test_ctx),
                "plan": plan,
                "shard": [si, n_shards],
                "out": f"{rel_out}/{s1_label}-s{si}",
            }
            for si in range(n_shards)
        ]
        _dispatch(root, desc_tasks, device)
        on_s1_cand_rows, on_s1_cand_meta = inc._merge_online_shards(
            root, [f"{rel_out}/{s1_label}-s{si}" for si in range(n_shards)], f"{rel_out}/{s1_label}"
        )
        on_s1_base_rows = pg.read_jsonl(root / REUSED_ROWS["v3_s1_g4_colloq_r2_test"])
        s1_base_table = inc.online_summary_table(on_s1_base_rows)
        s1_cand_table = on_s1_cand_meta["table"]
        desc = {
            "v3_s2_vs_v3_cons_s7": {
                "top1": inc.online_top1_paired(on_s7_rows, on_cand_rows),
                "flips_c1": inc.online_flips_paired(on_s7_rows, on_cand_rows),
            },
            "v3_s2_vs_inc_kl_r2_cons_s7": {
                "top1": inc.online_top1_paired(on_inc_rows, on_cand_rows),
                "flips_c1": inc.online_flips_paired(on_inc_rows, on_cand_rows),
            },
            "v3_s2_by_kind_vs_b12g4": _per_kind_online_compare(on_base_rows, on_cand_rows),
            "v3_s1_seed_repro": {
                "baseline_table": s1_base_table,
                "candidate_table": s1_cand_table,
                "rows_reduction_pct": rows_reduction_pct(
                    s1_base_table["all"]["mean_rows_key"], s1_cand_table["all"]["mean_rows_key"]
                ),
                "candidate_rescore": _rescore_skip_stats(on_s1_cand_rows),
                "top1_vs_b12g4": inc.online_top1_paired(on_s1_base_rows, on_s1_cand_rows),
                "flips_vs_b12g4": inc.online_flips_paired(on_s1_base_rows, on_s1_cand_rows),
                "flips_vs_rs_p05": inc.online_flips_paired(on_rs_rows, on_s1_cand_rows),
            },
        }
        (out / "descriptive.json").write_text(json.dumps(desc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    return result
