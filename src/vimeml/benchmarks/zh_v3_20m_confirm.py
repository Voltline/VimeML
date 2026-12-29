"""Preregistered single-shot r2 test and Standard blind confirmation for vimeml-zh-v3-20m (w6_m9_d384_s2).

Plan: docs/zh-CN/zh/benchmarks/confirmation-zh-v3-20m-plan.md (mirrored in docs/zh/benchmarks/).
Third opening of the r2 test splits (reusing SHA256-locked inc-kl-r2, rs-p05, and colloq-c40 rows).
"""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import queue
import subprocess
import sys
import time

from vimeml.benchmarks import newword_zh as N
from vimeml.benchmarks import pinyin_gen_zh as pg
from vimeml.benchmarks import zh_inc_kl_r2_confirm as inc
from vimeml.benchmarks import zh_newword_reuse_confirm as znr
from vimeml.benchmarks import zh_v2_confirm as v2
from vimeml.deployment import zh_inc_search as zis
from vimeml.training.data import file_sha

PLAN = "docs/zh-CN/zh/benchmarks/confirmation-zh-v3-20m-plan.md"
EN_PLAN = "docs/zh/benchmarks/confirmation-zh-v3-20m-plan.md"
SCRIPT = "scripts/zh/benchmarks/confirm_zh_v3_20m.py"
STANDARD_SCORER = "scripts/zh/benchmarks/score_standard_ime_zh.py"
BASE = "outputs/benchmarks/zh-v3-20m-confirmation"

COLLOQ_R1_FROZEN = inc.COLLOQ_R1_FROZEN
NEWWORD_R1_FROZEN = inc.NEWWORD_R1_FROZEN
COLLOQ_R2_FROZEN = inc.COLLOQ_R2_FROZEN
PUBLIC_R2_FROZEN = inc.PUBLIC_R2_FROZEN
NEWWORD_R2_FROZEN = inc.NEWWORD_R2_FROZEN
STD_FROZEN = inc.STD_FROZEN

COLLOQ_R2 = inc.COLLOQ_R2
PUBLIC_R2 = inc.PUBLIC_R2
NEWWORD_R2 = inc.NEWWORD_R2
STANDARD_NAME = inc.STANDARD_NAME

NR_RUN = inc.NR_RUN
INC_RUN = "outputs/benchmarks/zh-inc-kl-r2-confirmation/run-01"
V3_BUNDLE = "artifacts/releases/vimeml-zh-v3-20m/inference"
V3_FIXTURES = "outputs/vime-fixtures/zh-incremental-v3-20m-w6_m9_d384_s2"
JUDGED_NEWWORD = "outputs/eval-zh-v3/w6_m9_d384_s2/newword"
JUDGED_COLLOQ = "outputs/eval-zh-v3/w6_m9_d384_s2/colloq-self"

ALPHA = 0.05
G4_TOP1_MARGIN_PTS = -1.5
CONT_ID_EXPECTED = 37
V3_POLICIES = ("v3_cons_s6", "v3_cons_s7", "v3_s7_b12_g4", "v3_s6_b12_g4")
V3_BS_POLICIES = ("v3_cons_s6", "v3_s7_b12_g4")

MODELS = {
    "zh-v1": inc.MODELS["zh-v1"],
    "c40": inc.MODELS["c40"],
    "rs-p05": inc.MODELS["rs-p05"],
    "inc-kl-r2": inc.MODELS["inc-kl-r2"],
    "v3-s2": {
        "checkpoint": "artifacts/models/v3-w6_m9_d384_s2-inc/final.pt",
        "sha256": "52b44967d918e736a5ec9f5fbcce4b7de55d5c1c5f9bcc5af95f20636ea71e30",
    },
}
DESCRIPTIVE_MODELS = {
    "v3-s1": {
        "checkpoint": "artifacts/models/v3-w6_m9_d384_s1-inc/final.pt",
        "sha256": "b9aa83c0ba64af4d4ba44936fa7cea3490c812f0c7049b0f563bcff9f812ab46",
    },
}
ALL_MODELS = {**MODELS, **DESCRIPTIVE_MODELS}

REUSED_ROWS = {
    **inc.REUSED_ROWS,
    "inc_newword_test": f"{INC_RUN}/inc-kl-r2-newword-test/rows.jsonl",
    "inc_colloq_r2_test": f"{INC_RUN}/inc-kl-r2-colloq-r2-test/rows.jsonl",
    "inc_public_r2_test": f"{INC_RUN}/inc-kl-r2-public-r2-test/rows.jsonl",
    "online_inc_s7_colloq_r2_test": f"{INC_RUN}/online-inc-kl-r2-cons-s7-colloq-r2-test/rows.jsonl",
    "online_rs_s7_colloq_r2_test": f"{INC_RUN}/online-rsp05-cons-s7-colloq-r2-test/rows.jsonl",
    "inc_colloq_r2_dev": f"{INC_RUN}/inc-kl-r2-colloq-r2-development/rows.jsonl",
    "inc_public_r2_dev": f"{INC_RUN}/inc-kl-r2-public-r2-development/rows.jsonl",
}

SHA256 = {
    **{k: v for k, v in inc.SHA256.items() if not k.startswith(inc.INC_BUNDLE) and not k.startswith(inc.INC_FIXTURES)
       and not k.startswith(inc.JUDGED_NEWWORD) and not k.startswith(inc.JUDGED_COLLOQ)},
    MODELS["v3-s2"]["checkpoint"]: MODELS["v3-s2"]["sha256"],
    f"{V3_BUNDLE}/manifest.json": "828efcab4ba0495760995b80488cabb5ec498f9012c4296533f75d7207a82ed2",
    f"{V3_BUNDLE}/weights.pt": "0a44cdfd4e68f9eb284bceea3548fe68d9d9e2beab92ef4db24273ffd5f766c3",
    f"{V3_BUNDLE}/config.json": "561d7ca7864831fd76a5fd7c966446d0e85f77dd0bfa2d7880a5ad9d4b8b451a",
    f"{V3_FIXTURES}/meta.json": "cae544770648514318ebbe327cb876973174c699506b1d33a2531eb451089482",
    f"{V3_FIXTURES}/trajectories.jsonl": "08c1539abd9e08d0bd1c7f7f0a29de40730f08de63403d867a2ff77a6950dcd7",
    f"{V3_FIXTURES}/backspace_cases.jsonl": "c32ee3571e63ce19a50f444b4bb57bbfd2f057edfc35bdd6496990c4125e66b7",
    f"{JUDGED_NEWWORD}/rows.jsonl": "aaad82b6288cd078037940be45a98f28b89297187f8ce77a7794ebd73c26f3b7",
    f"{JUDGED_COLLOQ}/rows.jsonl": "d55b66f08d448603b0077f9381d1532c91a928135e2b31acf67fa38d911e6bb4",
    f"{INC_RUN}/summary.json": "8b8cd2da403ea7db895bf9b51b25c3adfefd0eda6125d1db9203f73ad8353e50",
    REUSED_ROWS["inc_newword_test"]: "6a2721aa3834560997e73b8e1deac0027e2c403d0131f85b8fe85acd2521a9bf",
    REUSED_ROWS["inc_colloq_r2_test"]: "b121d1d7cfc7e7521863a74023befad18f1b21ce8dd6da18ce94361a8f175b5d",
    REUSED_ROWS["inc_public_r2_test"]: "3d67110837b93e7f794a39a06d7c3793c1b45617c83e889dfb1acdf483f20570",
    REUSED_ROWS["online_inc_s7_colloq_r2_test"]: "9d3143dd11808118fcb95fdff36c78fecbeb8ec5a14e9ea3867bb8fc79586604",
    REUSED_ROWS["online_rs_s7_colloq_r2_test"]: "2bab03f2267ee311af34eba0223d9b8e4317d5a4fc862dc53dd7016cb43dca59",
    REUSED_ROWS["inc_colloq_r2_dev"]: "af4fe595c60dd1a85661124273652cce514f4f78f590813524f432c96d434fa7",
    REUSED_ROWS["inc_public_r2_dev"]: "053f68572f94cd727ef658af3925332c07aa1014f533f1ae850657a19d89dbd7",
}

COMMITTED = (
    PLAN,
    EN_PLAN,
    SCRIPT,
    "src/vimeml/benchmarks/zh_v3_20m_confirm.py",
    "src/vimeml/benchmarks/zh_inc_kl_r2_confirm.py",
    "src/vimeml/deployment/zh_inc_search.py",
    "src/vimeml/deployment/zh_v3_coreml.py",
    "src/vimeml/training/model_zh_v3.py",
    "src/vimeml/training/zh_desktop.py",
    "src/vimeml/benchmarks/zh_newword_reuse_confirm.py",
    "src/vimeml/benchmarks/newword_zh.py",
    "src/vimeml/benchmarks/pinyin_gen_zh.py",
    "src/vimeml/benchmarks/zh13_lm_scores.py",
    "src/vimeml/deployment/zh_search.py",
    "src/vimeml/deployment/zh_torch_backend.py",
    STANDARD_SCORER,
)


def decide(
    h1_s7_flips_vs_rs,
    h1_g4_flips_vs_rs,
    g1_s7_top1_vs_inc,
    g1_s7_flips_vs_inc,
    g2_g4_top1_vs_rs,
    g2_g4_top1_vs_inc,
    g3_colloq_full_vs_inc,
    g4_public_full_vs_inc,
    g5_nw_b_vs_inc,
    g5_nw_b_vs_c40,
    g6_nw_o_vs_inc,
    g7_std_vs_v1,
    g7_std_vs_inc,
):
    def _std_drop(comp):
        t = comp["top1"]
        return t["net"] < 0 and t["exact_mcnemar_p"] < ALPHA

    def _flip_increase(comp):
        return comp["net_flips"] > 0 and comp["p"] < ALPHA

    result = {
        "h1_cons_s7_flips_reduced_vs_rs_p05": bool(h1_s7_flips_vs_rs["net_flips"] < 0 and h1_s7_flips_vs_rs["p"] < ALPHA),
        "h1_s7_b12_g4_flips_reduced_vs_rs_p05": bool(h1_g4_flips_vs_rs["net_flips"] < 0 and h1_g4_flips_vs_rs["p"] < ALPHA),
        "g1_online_s7_top1_no_drop_vs_inc": not v2.significant_loss(g1_s7_top1_vs_inc),
        "g1_online_s7_flips_no_increase_vs_inc": not _flip_increase(g1_s7_flips_vs_inc),
        "g2_online_g4_top1_no_drop_vs_rs_p05": not v2.significant_loss(g2_g4_top1_vs_rs),
        "g2_online_g4_top1_margin_vs_inc": bool(g2_g4_top1_vs_inc["diff"] >= G4_TOP1_MARGIN_PTS),
        "g3_colloq_r2_full_no_drop_vs_inc": not v2.significant_loss(g3_colloq_full_vs_inc),
        "g4_public_r2_full_no_drop_vs_inc": not v2.significant_loss(g4_public_full_vs_inc),
        "g5_newword_b_no_drop_vs_inc": not v2.significant_loss(g5_nw_b_vs_inc),
        "g5_newword_b_above_c40": v2.significant_gain(g5_nw_b_vs_c40),
        "g6_newword_o_no_drop_vs_inc": not v2.significant_loss(g6_nw_o_vs_inc),
        "g7_standard_blind_no_drop_vs_v1": not _std_drop(g7_std_vs_v1),
        "g7_standard_blind_no_drop_vs_inc": not _std_drop(g7_std_vs_inc),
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
    for name in (COLLOQ_R2, PUBLIC_R2, NEWWORD_R2, STANDARD_NAME, "w6_m9_d384_s2", "inc-kl-r2", "rs-p05", "colloq-c40"):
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


def _run_golden_fixture_check(root):
    """Verify portable zh_inc_search reproduces all 144 v3 trajectories and 20 backspace cases."""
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

    traj_checked = traj_mismatched = 0
    for row in pg.read_jsonl(root / V3_FIXTURES / "trajectories.jsonl"):
        pname = row["policy"]
        if pname not in V3_POLICIES:
            continue
        pol = zis.named_policy(pname)
        dec = zis.TrajectoryDecoder(
            backend, sp, index, pol, row["context"], char_map, valid_syls, valid_inits, cont_id=cont_id
        )
        for st in row["steps"]:
            pred, _ = dec.step(st["keys"])
            if (
                pred != st["top1"]
                or dec.committed_text != st["committed_text"]
                or dec.committed_key_pos != st["committed_key_pos"]
            ):
                traj_mismatched += 1
        traj_checked += 1

    bs_checked = bs_failed = 0
    for row in pg.read_jsonl(root / V3_FIXTURES / "backspace_cases.jsonl"):
        pname = row["policy"]
        if pname not in V3_BS_POLICIES:
            continue
        pol = zis.named_policy(pname)
        inner = zis.TrajectoryDecoder(
            backend, sp, index, pol, row["context"], char_map, valid_syls, valid_inits, cont_id=cont_id
        )
        dec = zis.SnapshotStackDecoder(inner)
        ok = True
        for st in row["sequence"]:
            pred, _ = dec.step_to(st["keys"])
            if pred != st["expected_top1"]:
                ok = False
        bs_checked += 1
        if not ok:
            bs_failed += 1

    passed = (
        cont_id == CONT_ID_EXPECTED
        and traj_checked == 144
        and traj_mismatched == 0
        and bs_checked == 20
        and bs_failed == 0
    )
    return {
        "cont_id": cont_id,
        "trajectories_checked": traj_checked,
        "trajectory_step_mismatches": traj_mismatched,
        "backspace_checked": bs_checked,
        "backspace_failed": bs_failed,
        "passed": passed,
    }


def _run_full_worker(root, spec):
    out_dir = root / spec["out"]
    if (out_dir / "meta.json").exists():
        return
    checkpoint = root / ALL_MODELS[spec["model"]]["checkpoint"]
    contexts = Path(spec["contexts"]) if spec.get("contexts") else None
    pg.run(
        checkpoint,
        root / v2.TOKENIZER,
        root / v2.READINGS,
        root / spec["frozen"],
        out_dir,
        v2.MODE,
        v2.BEAM,
        v2.TOPK,
        checkpoint,
        spec["device"],
        split=spec["split"],
        contexts=contexts,
        confirmation=spec.get("plan"),
    )


def _run_online_shard_worker(root, spec):
    import torch
    from vimeml.benchmarks.zh13_lm_scores import load as load_zh
    from vimeml.deployment import zh_search as zs
    from vimeml.deployment.zh_torch_backend import ModelBatchBackend
    from vimeml.posttraining.zh_readings import ReadingTable

    out_dir = root / spec["out"]
    if (out_dir / "meta.json").exists():
        return
    torch.set_num_threads(2)
    ckpt = root / ALL_MODELS[spec["model"]]["checkpoint"]
    model, sp, meta = load_zh(ckpt, root / v2.TOKENIZER, spec["device"])
    model.float().eval()
    cont_id = zis.resolve_cont_id(sp)
    if cont_id != CONT_ID_EXPECTED:
        raise RuntimeError(f"Expected CONT_ID={CONT_ID_EXPECTED}, got {cont_id}")
    table = ReadingTable(str(root / v2.READINGS))
    index = zs.Index(sp, table)
    char_map, _, valid_syls, valid_inits = zis.build_char_spellings_map(table)
    backend = ModelBatchBackend(model, spec["device"])
    pol = zis.named_policy(spec["policy"])

    records, contexts = pg.load_set(
        root / spec["frozen"], 0, spec["split"], Path(spec["contexts"]), spec.get("plan")
    )
    items = []
    idx = 0
    for rec in records:
        ctx = contexts.get(rec["id"], "")
        for kind, keys in pg.inputs(rec):
            items.append((idx, rec["id"], rec.get("group") or rec["id"], kind, keys, rec["text"], ctx))
            idx += 1

    si, sn = spec["shard"]
    my_items = items[si::sn]
    started = time.monotonic()
    rows = []
    for n, (item_idx, rid, grp, kind, keys, gold, ctx) in enumerate(my_items, 1):
        dec = zis.TrajectoryDecoder(
            backend, sp, index, pol, ctx, char_map, valid_syls, valid_inits, cont_id=cont_id
        )
        preds = []
        row_counts = []
        rescore_calls = 0
        for t in range(1, len(keys) + 1):
            p, st = dec.step(keys[:t])
            preds.append(p)
            row_counts.append(st["decode_rows"])
            rescore_calls += int(st.get("rescore_called", 0))
        tm = zis.trajectory_metrics(gold, preds)
        rows.append({
            "idx": item_idx,
            "id": rid,
            "group": grp,
            "kind": kind,
            "input": keys,
            "final_hit": tm["final_hit"],
            "transitions": tm["transitions"],
            "flips_c1": tm["flips_c1"],
            "flips_c2": tm["flips_c2"],
            "aba": tm["aba"],
            "committed_chars": len(dec.committed_text),
            "mean_rows": round(sum(row_counts) / max(1, len(row_counts)), 2),
            "rescore_calls": rescore_calls,
            "steps": len(keys),
        })
        if n % 150 == 0 or n == len(my_items):
            print(f"[{spec['out']}] {n}/{len(my_items)} ({time.monotonic() - started:.0f}s)", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "rows.jsonl", "w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    info = {
        "model": spec["model"],
        "policy": spec["policy"],
        "checkpoint_sha256": meta["checkpoint_sha256"],
        "cont_id": cont_id,
        "shard": [si, sn],
        "inputs": len(rows),
        "total_inputs": len(items),
        "seconds": round(time.monotonic() - started, 1),
    }
    (out_dir / "meta.json").write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8")


def _run_standard_worker(root, spec):
    from vimeml.benchmarks.zh13_lm_scores import run as score_lm

    score_dir = root / spec["out"]
    if (score_dir / "summary.json").exists():
        return
    scores_path = score_dir.parent / f"{score_dir.name}-scores.jsonl"
    if not scores_path.exists():
        score_lm(
            root / ALL_MODELS[spec["model"]]["checkpoint"],
            root / v2.TOKENIZER,
            root / STD_FROZEN,
            scores_path,
            track=spec["track"],
            device=spec["device"],
            split="blind",
            blind_plan=spec["plan"],
        )
    cmd = [
        sys.executable, "-I", "-X", "utf8", str(root / STANDARD_SCORER),
        "score", str(root / STD_FROZEN), str(score_dir),
        "--track", spec["track"], "--split", "blind",
        "--scores", str(scores_path), "--name", spec["name"],
        "--blind-plan", str(root / PLAN),
    ]
    done = subprocess.run(cmd, check=False)
    if done.returncode:
        raise RuntimeError(f"score_standard_ime_zh failed ({done.returncode}) for {spec['out']}")


def run_worker(root, spec):
    root = Path(root)
    task = spec["task"]
    if task == "full":
        _run_full_worker(root, spec)
    elif task == "online":
        _run_online_shard_worker(root, spec)
    elif task == "standard":
        _run_standard_worker(root, spec)
    else:
        raise ValueError(f"Unknown worker task: {task}")


def _task_done(root, spec):
    if spec["task"] == "standard":
        return (root / spec["out"] / "summary.json").exists()
    return (root / spec["out"] / "meta.json").exists()


def _dispatch(root, tasks, device_spec="cuda"):
    pending = [t for t in tasks if not _task_done(root, t)]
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


def run(root, device="cuda", preflight_only=False, descriptive=True):
    root = Path(root)
    check_identities(root, descriptive=descriptive)
    plan = check_committed(root)
    ledger = root / BASE / "consumption.json"
    record = json.loads(ledger.read_text(encoding="utf-8")) if ledger.exists() else {
        "benchmarks": [
            f"{COLLOQ_R2} test (third opening)",
            f"{PUBLIC_R2} test (third opening)",
            f"{NEWWORD_R2} test (third opening)",
            f"{STANDARD_NAME} blind",
        ],
        "candidate": "vimeml-zh-v3-20m (w6_m9_d384_s2)",
        "baseline": "inc-kl-r2 (deployed vimeml-zh-v2-20m) / rs-p05 (pre-stability)",
        "attempts": [],
    }
    if any(a["status"] == "finished" for a in record["attempts"]):
        raise SystemExit("the vimeml-zh-v3-20m confirmation already finished; it is not rerun")

    (root / BASE).mkdir(parents=True, exist_ok=True)
    out = root / BASE / f"run-{len(list((root / BASE).glob('run-*'))) + 1:02d}"
    out.mkdir()
    rel_out = out.relative_to(root).as_posix()

    # Step 2: Preflight (development + golden fixtures only; test/blind unopened).
    golden = _run_golden_fixture_check(root)
    preflight_tasks = [
        {
            "task": "full",
            "model": "v3-s2",
            "frozen": NEWWORD_R1_FROZEN,
            "out": f"{rel_out}/preflight-newword-development",
            "split": "development",
            "contexts": None,
            "plan": None,
        },
        {
            "task": "full",
            "model": "v3-s2",
            "frozen": COLLOQ_R1_FROZEN,
            "out": f"{rel_out}/preflight-colloq-development",
            "split": "development",
            "contexts": None,
            "plan": None,
        },
    ]
    _dispatch(root, preflight_tasks, device)

    nw_check = v2.preflight_check(
        pg.read_jsonl(root / JUDGED_NEWWORD / "rows.jsonl"),
        pg.read_jsonl(out / "preflight-newword-development/rows.jsonl"),
    )
    col_check = v2.preflight_check(
        pg.read_jsonl(root / JUDGED_COLLOQ / "rows.jsonl"),
        pg.read_jsonl(out / "preflight-colloq-development/rows.jsonl"),
    )
    preflight = {
        "golden_incremental": golden,
        "newword_development": nw_check,
        "colloq_development": col_check,
        "reused_rows_sha256": {k: SHA256[v] for k, v in REUSED_ROWS.items()},
        "passed": bool(golden["passed"] and nw_check["passed"] and col_check["passed"]),
    }
    (out / "preflight.json").write_text(json.dumps(preflight, indent=1) + "\n", encoding="utf-8")
    if not preflight["passed"]:
        raise SystemExit(f"preflight failed ({preflight}); test/blind not opened")
    if preflight_only:
        return {"preflight": preflight, "directory": str(out)}

    # Step 3: Record consumption before opening test/blind.
    attempt = {
        "directory": out.name,
        "plan": plan,
        "status": "opened",
        "opened_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    record["attempts"].append(attempt)
    ledger.write_text(json.dumps(record, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    nw_test_ctx = root / NEWWORD_R2_FROZEN / "test-contexts.jsonl"
    col_test_ctx = root / COLLOQ_R2_FROZEN / "test-contexts.jsonl"
    pub_test_ctx = root / NR_RUN / "public-r2-test-contexts.jsonl"
    devices = [d.strip() for d in device.split(",") if d.strip()] or ["cuda"]
    n_shards = max(1, len(devices))

    core_tasks = [
        {"task": "full", "model": "v3-s2", "frozen": NEWWORD_R2_FROZEN,
         "out": f"{rel_out}/v3-s2-newword-test", "split": "test", "contexts": str(nw_test_ctx), "plan": plan},
        {"task": "full", "model": "v3-s2", "frozen": COLLOQ_R2_FROZEN,
         "out": f"{rel_out}/v3-s2-colloq-r2-test", "split": "test", "contexts": str(col_test_ctx), "plan": plan},
        {"task": "full", "model": "v3-s2", "frozen": PUBLIC_R2_FROZEN,
         "out": f"{rel_out}/v3-s2-public-r2-test", "split": "test", "contexts": str(pub_test_ctx), "plan": plan},
        {"task": "standard", "model": "zh-v1", "track": "full", "name": "vimeml-tiny-zh-v1",
         "out": f"{rel_out}/std-zh-v1-full-blind", "plan": plan},
        {"task": "standard", "model": "inc-kl-r2", "track": "full", "name": "inc-kl-r2",
         "out": f"{rel_out}/std-inc-kl-r2-full-blind", "plan": plan},
        {"task": "standard", "model": "v3-s2", "track": "full", "name": "v3-w6_m9_d384_s2",
         "out": f"{rel_out}/std-v3-s2-full-blind", "plan": plan},
    ]
    online_core_specs = [
        ("v3-s2", "v3_cons_s7", "online-v3-s2-cons-s7-colloq-r2-test"),
        ("v3-s2", "v3_s7_b12_g4", "online-v3-s2-s7-b12-g4-colloq-r2-test"),
    ]
    for model_key, pol_name, label in online_core_specs:
        for si in range(n_shards):
            core_tasks.append({
                "task": "online",
                "model": model_key,
                "policy": pol_name,
                "frozen": COLLOQ_R2_FROZEN,
                "split": "test",
                "contexts": str(col_test_ctx),
                "plan": plan,
                "shard": [si, n_shards],
                "out": f"{rel_out}/{label}-s{si}",
            })
    _dispatch(root, core_tasks, device)

    on_rs_s7_rows = pg.read_jsonl(root / REUSED_ROWS["online_rs_s7_colloq_r2_test"])
    on_inc_s7_rows = pg.read_jsonl(root / REUSED_ROWS["online_inc_s7_colloq_r2_test"])
    on_v3_s7_rows, on_v3_s7_meta = inc._merge_online_shards(
        root,
        [f"{rel_out}/online-v3-s2-cons-s7-colloq-r2-test-s{si}" for si in range(n_shards)],
        f"{rel_out}/online-v3-s2-cons-s7-colloq-r2-test",
    )
    on_v3_g4_rows, on_v3_g4_meta = inc._merge_online_shards(
        root,
        [f"{rel_out}/online-v3-s2-s7-b12-g4-colloq-r2-test-s{si}" for si in range(n_shards)],
        f"{rel_out}/online-v3-s2-s7-b12-g4-colloq-r2-test",
    )

    lam = v2.LAMBDA
    nw_records = znr._strip_newword_records(root, NEWWORD_R2_FROZEN, "test")
    nw_c40 = pg.read_jsonl(root / REUSED_ROWS["c40_newword_test"])
    nw_inc = pg.read_jsonl(root / REUSED_ROWS["inc_newword_test"])
    nw_v3 = pg.read_jsonl(out / "v3-s2-newword-test/rows.jsonl")
    col_c40 = pg.read_jsonl(root / REUSED_ROWS["c40_colloq_r2_test"])
    col_inc = pg.read_jsonl(root / REUSED_ROWS["inc_colloq_r2_test"])
    col_v3 = pg.read_jsonl(out / "v3-s2-colloq-r2-test/rows.jsonl")
    pub_c40 = pg.read_jsonl(root / REUSED_ROWS["c40_public_r2_test"])
    pub_inc = pg.read_jsonl(root / REUSED_ROWS["inc_public_r2_test"])
    pub_v3 = pg.read_jsonl(out / "v3-s2-public-r2-test/rows.jsonl")

    h1_s7_flips = inc.online_flips_paired(on_rs_s7_rows, on_v3_s7_rows, include_cluster_ids=True)
    h1_g4_flips = inc.online_flips_paired(on_rs_s7_rows, on_v3_g4_rows, include_cluster_ids=True)
    g1_s7_top1_vs_inc = inc.online_top1_paired(on_inc_s7_rows, on_v3_s7_rows)
    g1_s7_flips_vs_inc = inc.online_flips_paired(on_inc_s7_rows, on_v3_s7_rows)
    g2_g4_top1_vs_rs = inc.online_top1_paired(on_rs_s7_rows, on_v3_g4_rows)
    g2_g4_top1_vs_inc = inc.online_top1_paired(on_inc_s7_rows, on_v3_g4_rows)
    g3_colloq_full = znr._pinyin_paired(col_inc, col_v3, lam)
    g4_public_full = znr._pinyin_paired(pub_inc, pub_v3, lam)
    g5_nw_b_vs_inc = znr._newword_paired(
        znr._newword_filter(nw_inc, nw_records, ("b",)),
        znr._newword_filter(nw_v3, nw_records, ("b",)),
        nw_records, lam, N.top1,
    )
    g5_nw_b_vs_c40 = znr._newword_paired(
        znr._newword_filter(nw_c40, nw_records, ("b",)),
        znr._newword_filter(nw_v3, nw_records, ("b",)),
        nw_records, lam, N.top1,
    )
    g6_nw_o_vs_inc = znr._newword_paired(
        znr._newword_filter(nw_inc, nw_records, ("o",)),
        znr._newword_filter(nw_v3, nw_records, ("o",)),
        nw_records, lam, N.top1,
    )
    g7_std_vs_v1 = inc._std_compare(
        root, out / "std-zh-v1-full-blind", out / "std-v3-s2-full-blind", out / "compare-std-v3-vs-v1-full.json"
    )
    g7_std_vs_inc = inc._std_compare(
        root, out / "std-inc-kl-r2-full-blind", out / "std-v3-s2-full-blind", out / "compare-std-v3-vs-inc-full.json"
    )

    decision = decide(
        h1_s7_flips, h1_g4_flips,
        g1_s7_top1_vs_inc, g1_s7_flips_vs_inc,
        g2_g4_top1_vs_rs, g2_g4_top1_vs_inc,
        g3_colloq_full, g4_public_full,
        g5_nw_b_vs_inc, g5_nw_b_vs_c40,
        g6_nw_o_vs_inc, g7_std_vs_v1, g7_std_vs_inc,
    )

    g4_total_steps = sum(int(r.get("steps", 0)) for r in on_v3_g4_rows)
    g4_total_rescore = sum(int(r.get("rescore_calls", 0)) for r in on_v3_g4_rows)
    g4_skip_rate = round(100.0 * (1.0 - g4_total_rescore / max(1, g4_total_steps)), 2)

    result = {
        "candidate": "vimeml-zh-v3-20m (w6_m9_d384_s2)",
        "baseline": "inc-kl-r2 (deployed vimeml-zh-v2-20m) / rs-p05 (pre-stability)",
        "plan": plan,
        "opening": "third opening of r2 test splits (first rs-p05 2026-12-08, second inc-kl-r2 2026-12-22)",
        "settings": {
            "full_decode": {"mode": v2.MODE, "beam": v2.BEAM, "topk": v2.TOPK, "lambda": lam, "prior": "self"},
            "online_primary_policies": ["v3_cons_s7", "v3_s7_b12_g4"],
            "cont_id": CONT_ID_EXPECTED,
            "g4_rescore_skip_rate_pct": g4_skip_rate,
            "g4_top1_margin_pts_vs_inc": G4_TOP1_MARGIN_PTS,
        },
        "decision": decision,
        "h1": {
            "cons_s7_vs_rs_p05": h1_s7_flips,
            "s7_b12_g4_vs_rs_p05": h1_g4_flips,
        },
        "guards": {
            "g1_online_s7_top1_vs_inc": g1_s7_top1_vs_inc,
            "g1_online_s7_flips_vs_inc": g1_s7_flips_vs_inc,
            "g2_online_g4_top1_vs_rs_p05": g2_g4_top1_vs_rs,
            "g2_online_g4_top1_vs_inc": g2_g4_top1_vs_inc,
            "g3_colloq_r2_full_vs_inc": g3_colloq_full,
            "g4_public_r2_full_vs_inc": g4_public_full,
            "g5_newword_b_vs_inc": g5_nw_b_vs_inc,
            "g5_newword_b_vs_c40": g5_nw_b_vs_c40,
            "g6_newword_o_vs_inc": g6_nw_o_vs_inc,
            "g7_standard_blind_full_vs_v1": g7_std_vs_v1,
            "g7_standard_blind_full_vs_inc": g7_std_vs_inc,
        },
        "table": {
            "online_colloq_r2_test": {
                "rs-p05_cons_s7": inc.online_summary_table(on_rs_s7_rows),
                "inc-kl-r2_cons_s7": inc.online_summary_table(on_inc_s7_rows),
                "v3-s2_cons_s7": on_v3_s7_meta["table"],
                "v3-s2_s7_b12_g4": on_v3_g4_meta["table"],
            },
            "colloq_r2_test_full": {
                "c40": znr._pinyin_table(col_c40, lam),
                "inc-kl-r2": znr._pinyin_table(col_inc, lam),
                "v3-s2": znr._pinyin_table(col_v3, lam),
            },
            "public_r2_test_full": {
                "c40": znr._pinyin_table(pub_c40, lam),
                "inc-kl-r2": znr._pinyin_table(pub_inc, lam),
                "v3-s2": znr._pinyin_table(pub_v3, lam),
            },
            "newword_test_full": {
                m: {g: znr._newword_stats(znr._newword_filter(rs, nw_records, ss), nw_records, lam)
                    for g, ss in znr.SUBSETS.items()}
                for m, rs in (("c40", nw_c40), ("inc-kl-r2", nw_inc), ("v3-s2", nw_v3))
            },
            "standard_blind_full": {
                "zh-v1": inc._std_summary(out / "std-zh-v1-full-blind"),
                "inc-kl-r2": inc._std_summary(out / "std-inc-kl-r2-full-blind"),
                "v3-s2": inc._std_summary(out / "std-v3-s2-full-blind"),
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
        desc_tasks = [
            {"task": "full", "model": "v3-s1", "frozen": NEWWORD_R2_FROZEN,
             "out": f"{rel_out}/v3-s1-newword-test", "split": "test", "contexts": str(nw_test_ctx), "plan": plan},
            {"task": "full", "model": "v3-s1", "frozen": COLLOQ_R2_FROZEN,
             "out": f"{rel_out}/v3-s1-colloq-r2-test", "split": "test", "contexts": str(col_test_ctx), "plan": plan},
            {"task": "full", "model": "v3-s1", "frozen": PUBLIC_R2_FROZEN,
             "out": f"{rel_out}/v3-s1-public-r2-test", "split": "test", "contexts": str(pub_test_ctx), "plan": plan},
            {"task": "full", "model": "v3-s2", "frozen": COLLOQ_R2_FROZEN,
             "out": f"{rel_out}/v3-s2-colloq-r2-development", "split": "development", "contexts": None, "plan": None},
            {"task": "full", "model": "v3-s2", "frozen": PUBLIC_R2_FROZEN,
             "out": f"{rel_out}/v3-s2-public-r2-development", "split": "development", "contexts": None, "plan": None},
            {"task": "standard", "model": "v3-s1", "track": "full", "name": "v3-w6_m9_d384_s1",
             "out": f"{rel_out}/std-v3-s1-full-blind", "plan": plan},
            {"task": "standard", "model": "zh-v1", "track": "abbrev", "name": "vimeml-tiny-zh-v1",
             "out": f"{rel_out}/std-zh-v1-abbrev-blind", "plan": plan},
            {"task": "standard", "model": "inc-kl-r2", "track": "abbrev", "name": "inc-kl-r2",
             "out": f"{rel_out}/std-inc-kl-r2-abbrev-blind", "plan": plan},
            {"task": "standard", "model": "v3-s2", "track": "abbrev", "name": "v3-w6_m9_d384_s2",
             "out": f"{rel_out}/std-v3-s2-abbrev-blind", "plan": plan},
            {"task": "standard", "model": "v3-s1", "track": "abbrev", "name": "v3-w6_m9_d384_s1",
             "out": f"{rel_out}/std-v3-s1-abbrev-blind", "plan": plan},
        ]
        online_desc_specs = [
            ("v3-s2", "v3_cons_s6", "online-v3-s2-cons-s6-colloq-r2-test"),
            ("v3-s2", "v3_s6_b12_g4", "online-v3-s2-s6-b12-g4-colloq-r2-test"),
            ("v3-s1", "v3_cons_s7", "online-v3-s1-cons-s7-colloq-r2-test"),
            ("v3-s1", "v3_s7_b12_g4", "online-v3-s1-s7-b12-g4-colloq-r2-test"),
        ]
        for model_key, pol_name, label in online_desc_specs:
            for si in range(n_shards):
                desc_tasks.append({
                    "task": "online",
                    "model": model_key,
                    "policy": pol_name,
                    "frozen": COLLOQ_R2_FROZEN,
                    "split": "test",
                    "contexts": str(col_test_ctx),
                    "plan": plan,
                    "shard": [si, n_shards],
                    "out": f"{rel_out}/{label}-s{si}",
                })
        _dispatch(root, desc_tasks, device)

        on_s2_s6_rows, on_s2_s6_meta = inc._merge_online_shards(
            root, [f"{rel_out}/online-v3-s2-cons-s6-colloq-r2-test-s{si}" for si in range(n_shards)],
            f"{rel_out}/online-v3-s2-cons-s6-colloq-r2-test",
        )
        on_s2_g6_rows, on_s2_g6_meta = inc._merge_online_shards(
            root, [f"{rel_out}/online-v3-s2-s6-b12-g4-colloq-r2-test-s{si}" for si in range(n_shards)],
            f"{rel_out}/online-v3-s2-s6-b12-g4-colloq-r2-test",
        )
        on_s1_s7_rows, on_s1_s7_meta = inc._merge_online_shards(
            root, [f"{rel_out}/online-v3-s1-cons-s7-colloq-r2-test-s{si}" for si in range(n_shards)],
            f"{rel_out}/online-v3-s1-cons-s7-colloq-r2-test",
        )
        on_s1_g4_rows, on_s1_g4_meta = inc._merge_online_shards(
            root, [f"{rel_out}/online-v3-s1-s7-b12-g4-colloq-r2-test-s{si}" for si in range(n_shards)],
            f"{rel_out}/online-v3-s1-s7-b12-g4-colloq-r2-test",
        )

        nw_s1 = pg.read_jsonl(out / "v3-s1-newword-test/rows.jsonl")
        col_s1 = pg.read_jsonl(out / "v3-s1-colloq-r2-test/rows.jsonl")
        pub_s1 = pg.read_jsonl(out / "v3-s1-public-r2-test/rows.jsonl")
        col_inc_d = pg.read_jsonl(root / REUSED_ROWS["inc_colloq_r2_dev"])
        col_v3_d = pg.read_jsonl(out / "v3-s2-colloq-r2-development/rows.jsonl")
        pub_inc_d = pg.read_jsonl(root / REUSED_ROWS["inc_public_r2_dev"])
        pub_v3_d = pg.read_jsonl(out / "v3-s2-public-r2-development/rows.jsonl")

        desc = {
            "online_colloq_r2_test_descriptive": {
                "v3-s2_cons_s6": {
                    "table": on_s2_s6_meta["table"],
                    "flips_vs_rs_p05": inc.online_flips_paired(on_rs_s7_rows, on_s2_s6_rows),
                    "top1_vs_inc": inc.online_top1_paired(on_inc_s7_rows, on_s2_s6_rows),
                },
                "v3-s2_s6_b12_g4": {
                    "table": on_s2_g6_meta["table"],
                    "flips_vs_rs_p05": inc.online_flips_paired(on_rs_s7_rows, on_s2_g6_rows),
                    "top1_vs_inc": inc.online_top1_paired(on_inc_s7_rows, on_s2_g6_rows),
                },
                "v3-s1_cons_s7": {
                    "table": on_s1_s7_meta["table"],
                    "flips_vs_rs_p05": inc.online_flips_paired(on_rs_s7_rows, on_s1_s7_rows),
                    "top1_vs_inc": inc.online_top1_paired(on_inc_s7_rows, on_s1_s7_rows),
                },
                "v3-s1_s7_b12_g4": {
                    "table": on_s1_g4_meta["table"],
                    "flips_vs_rs_p05": inc.online_flips_paired(on_rs_s7_rows, on_s1_g4_rows),
                    "top1_vs_inc": inc.online_top1_paired(on_inc_s7_rows, on_s1_g4_rows),
                },
            },
            "full_s1_vs_inc": {
                "colloq_r2_test": znr._pinyin_paired(col_inc, col_s1, lam),
                "public_r2_test": znr._pinyin_paired(pub_inc, pub_s1, lam),
                "newword_test_b": znr._newword_paired(
                    znr._newword_filter(nw_inc, nw_records, ("b",)),
                    znr._newword_filter(nw_s1, nw_records, ("b",)),
                    nw_records, lam, N.top1,
                ),
                "newword_test_o": znr._newword_paired(
                    znr._newword_filter(nw_inc, nw_records, ("o",)),
                    znr._newword_filter(nw_s1, nw_records, ("o",)),
                    nw_records, lam, N.top1,
                ),
            },
            "colloq_r2_test_s1_table": znr._pinyin_table(col_s1, lam),
            "public_r2_test_s1_table": znr._pinyin_table(pub_s1, lam),
            "newword_test_s1_table": {
                g: znr._newword_stats(znr._newword_filter(nw_s1, nw_records, ss), nw_records, lam)
                for g, ss in znr.SUBSETS.items()
            },
            "r2_development": {
                "colloq_r2": {
                    "inc-kl-r2": znr._pinyin_table(col_inc_d, lam),
                    "v3-s2": znr._pinyin_table(col_v3_d, lam),
                },
                "public_r2": {
                    "inc-kl-r2": znr._pinyin_table(pub_inc_d, lam),
                    "v3-s2": znr._pinyin_table(pub_v3_d, lam),
                },
            },
            "standard_blind": {
                "full_s1": inc._std_summary(out / "std-v3-s1-full-blind"),
                "full_s1_vs_v1": inc._std_compare(
                    root, out / "std-zh-v1-full-blind", out / "std-v3-s1-full-blind",
                    out / "compare-std-v3-s1-vs-v1-full.json",
                ),
                "full_s1_vs_inc": inc._std_compare(
                    root, out / "std-inc-kl-r2-full-blind", out / "std-v3-s1-full-blind",
                    out / "compare-std-v3-s1-vs-inc-full.json",
                ),
                "abbrev": {
                    "zh-v1": inc._std_summary(out / "std-zh-v1-abbrev-blind"),
                    "inc-kl-r2": inc._std_summary(out / "std-inc-kl-r2-abbrev-blind"),
                    "v3-s2": inc._std_summary(out / "std-v3-s2-abbrev-blind"),
                    "v3-s1": inc._std_summary(out / "std-v3-s1-abbrev-blind"),
                },
                "abbrev_v3_s2_vs_inc": inc._std_compare(
                    root, out / "std-inc-kl-r2-abbrev-blind", out / "std-v3-s2-abbrev-blind",
                    out / "compare-std-v3-s2-vs-inc-abbrev.json",
                ),
                "abbrev_v3_s2_vs_v1": inc._std_compare(
                    root, out / "std-zh-v1-abbrev-blind", out / "std-v3-s2-abbrev-blind",
                    out / "compare-std-v3-s2-vs-v1-abbrev.json",
                ),
            },
        }
        (out / "descriptive.json").write_text(json.dumps(desc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    return result
