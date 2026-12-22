"""Preregistered test/blind confirmation runner for inc-kl-r2 replacing rs-p05 as vimeml-zh-v2-20m.

Plan: docs/zh-CN/zh/benchmarks/confirmation-zh-inc-kl-r2-plan.md (mirrored in docs/zh/benchmarks/).
This is the second opening of the r2 test splits (against deployed baseline rs-p05).

Workflow (one shot):
1. Verify all registered files match their SHA256s and all plan/code files are committed and unmodified.
2. Preflight (development + golden fixtures only; test/blind remain closed on failure):
   - verify CONT_ID == 37, 72/72 incremental trajectories, and 10/10 backspace rollback cases;
   - regenerate inc-kl-r2 on ime-pinyin-zh-newword-v1 development and ime-pinyin-zh-colloq-v1-r1 development
     and compare against judged dev rows (flips <= 0.5%, |delta Top-1| <= 0.2 pt).
3. Record opened attempt in outputs/benchmarks/zh-inc-kl-r2-confirmation/consumption.json.
4. Generate/score core confirmation runs (reusing SHA256-locked rs-p05 and c40 full-decode r2 test rows):
   - H1: online cons_s7 keystroke character flips (Flip >= 1c) on ime-pinyin-zh-colloq-v1-r2 test
     (rsp05_cons_s7 -> inc_kl_r2_cons_s7);
   - Guard 1: online cons_s7 final-keystroke Top-1 on ime-pinyin-zh-colloq-v1-r2 test vs rs-p05;
   - Guard 2: full-decode self-rescored Top-1 on ime-pinyin-zh-colloq-v1-r2 test vs rs-p05;
   - Guard 3: full-decode self-rescored Top-1 on ime-pinyin-zh-v1-r2 test vs rs-p05;
   - Guard 4: full-decode self-rescored Top-1 on ime-pinyin-zh-newword-v1 test subset B
     (no significant drop vs rs-p05, AND remains significantly above colloq-c40);
   - Guard 5: full-decode self-rescored Top-1 on ime-pinyin-zh-newword-v1 test subset o vs rs-p05;
   - Guard 6: Standard blind full-pinyin rerank (1,445 items) vs vimeml-tiny-zh-v1 AND vs rs-p05.
5. Write summary.json (aggregate numbers and cluster IDs only) and close consumption.json.
6. Run descriptive-only evaluations (cons_s6, inc-kl-r2-s2, Standard abbrev, r2 development) -> descriptive.json.
"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import queue
import random
import subprocess
import sys
import time

from vimeml.benchmarks import newword_zh as N
from vimeml.benchmarks import pinyin_gen_zh as pg
from vimeml.benchmarks import zh_newword_reuse_confirm as znr
from vimeml.benchmarks import zh_v2_confirm as v2
from vimeml.deployment import zh_inc_search as zis
from vimeml.training.data import file_sha

PLAN = "docs/zh-CN/zh/benchmarks/confirmation-zh-inc-kl-r2-plan.md"
EN_PLAN = "docs/zh/benchmarks/confirmation-zh-inc-kl-r2-plan.md"
SCRIPT = "scripts/zh/benchmarks/confirm_zh_inc_kl_r2.py"
STANDARD_SCORER = "scripts/zh/benchmarks/score_standard_ime_zh.py"
BASE = "outputs/benchmarks/zh-inc-kl-r2-confirmation"

COLLOQ_R1_FROZEN = "outputs/benchmarks/ime-pinyin-zh-colloq-v1/frozen-r1"
NEWWORD_R1_FROZEN = "outputs/benchmarks/ime-pinyin-zh-newword-v1/frozen-r1"
COLLOQ_R2_FROZEN = "outputs/benchmarks/ime-pinyin-zh-colloq-v1/frozen-r2"
PUBLIC_R2_FROZEN = "outputs/benchmarks/ime-pinyin-zh-v1/frozen-r2"
NEWWORD_R2_FROZEN = "outputs/benchmarks/ime-pinyin-zh-newword-v1/frozen-r2"
STD_FROZEN = "outputs/benchmarks/ime-standard-zh-v1/frozen-r1"

COLLOQ_R2 = "ime-pinyin-zh-colloq-v1-r2"
PUBLIC_R2 = "ime-pinyin-zh-v1-r2"
NEWWORD_R2 = "ime-pinyin-zh-newword-v1"
STANDARD_NAME = "ime-standard-zh-v1-r1"

NR_RUN = "outputs/benchmarks/zh-newword-reuse-confirmation/run-01"
INC_BUNDLE = "artifacts/releases/vimeml-zh-v2-20m-inc-kl-r2/inference"
INC_FIXTURES = "outputs/vime-fixtures/zh-incremental-v2-20m-r2"
JUDGED_NEWWORD = "outputs/eval-zh-inc/r2-kl-w15-lr12/newword"
JUDGED_COLLOQ = "outputs/eval-zh-inc/r2-kl-w15-lr12/colloq-self"

ALPHA = 0.05
DRAWS = 20000
CONT_ID_EXPECTED = 37

MODELS = {
    "zh-v1": {
        "checkpoint": "artifacts/models/tiny-zh13-12k-fresh-s1-d384-l9/final.pt",
        "sha256": "44c423a1e7cb0e32161afc94d6167cabb439a3d25fd9de6d1fbb150a927542d4",
    },
    "c40": {
        "checkpoint": "artifacts/models/tiny-zh13-12k-pinyin-colloq-c40/final.pt",
        "sha256": "0ec5ffb110fc3959534858fe1a931f4c177878daa8db33bea861c843ca1c1027",
    },
    "rs-p05": {
        "checkpoint": "artifacts/models/tiny-zh13-12k-pinyin-rs-p05/final.pt",
        "sha256": "31f52f2b88f0884a29ae848fffe263253e4e4101d73e5801f67f186ff09e8cbc",
    },
    "inc-kl-r2": {
        "checkpoint": "artifacts/models/tiny-zh13-12k-pinyin-inc-kl-r2/final.pt",
        "sha256": "9d7433408dd0356d18ab7e3fbbe860f6c86ae4811b9c41acd63476dec164ba54",
    },
}
DESCRIPTIVE_MODELS = {
    "inc-kl-r2-s2": {
        "checkpoint": "artifacts/models/tiny-zh13-12k-pinyin-inc-kl-r2-s2/final.pt",
        "sha256": "a65b643f66b30b94fa8817509f62dd2b661b5d28ef8083887eb4ec7963786f80",
    },
}
ALL_MODELS = {**MODELS, **DESCRIPTIVE_MODELS}

REUSED_ROWS = {
    "rs_p05_newword_test": f"{NR_RUN}/rs-p05-newword-test/rows.jsonl",
    "rs_p05_colloq_r2_test": f"{NR_RUN}/rs-p05-colloq-r2-test/rows.jsonl",
    "rs_p05_public_r2_test": f"{NR_RUN}/rs-p05-public-r2-test/rows.jsonl",
    "c40_newword_test": f"{NR_RUN}/c40-newword-test/rows.jsonl",
    "c40_colloq_r2_test": f"{NR_RUN}/c40-colloq-r2-test/rows.jsonl",
    "c40_public_r2_test": f"{NR_RUN}/c40-public-r2-test/rows.jsonl",
    "rs_p05_colloq_r2_dev": f"{NR_RUN}/rs-p05-colloq-r2-development/rows.jsonl",
    "rs_p05_public_r2_dev": f"{NR_RUN}/rs-p05-public-r2-development/rows.jsonl",
    "c40_colloq_r2_dev": f"{NR_RUN}/c40-colloq-r2-development/rows.jsonl",
    "c40_public_r2_dev": f"{NR_RUN}/c40-public-r2-development/rows.jsonl",
}

SHA256 = {
    v2.TOKENIZER: "68bd37c45bcb018b32b2eef5b241561ab5b6dc1b77c1c3aadcc1b41c4bf47e5a",
    v2.READINGS: "3a1654cd5ce20ecacd88046186c34ad87e748a494f7078f23c1ad15492eb0c8a",
    f"{COLLOQ_R1_FROZEN}/manifest.json": "f94a76df52a31805bccd028e41518ffab2673c8c5367707d7ed758d0c3e88c21",
    f"{NEWWORD_R1_FROZEN}/manifest.json": "5699d9ea2411ac9aa368c0a2447a43231faa36e8390ad228ee9e08ecb4658624",
    f"{COLLOQ_R2_FROZEN}/manifest.json": "6018542bc5862d4df8be9e98f1790b70828e5611368900b9098b86d6dac97630",
    f"{COLLOQ_R2_FROZEN}/test-contexts.jsonl": "db72f0514bf9d9c3f03486971a1977d54d10f112b55cc27ab110799fdaf8414c",
    f"{PUBLIC_R2_FROZEN}/manifest.json": "1561cfbcbd2f858e886a3e67a400a84d78a3ef4e4412cdf27b2ce727ff17750e",
    f"{PUBLIC_R2_FROZEN}/development-contexts.jsonl": "bf14016de2f7263c195a4d1ef6a977a00cd2b5d39c3e8e70310e41272e7e8c33",
    f"{NEWWORD_R2_FROZEN}/manifest.json": "6084a42f477a56e8db95b656300a7e03ba0c2e3d387be7c8c9d393b9d389531c",
    f"{NEWWORD_R2_FROZEN}/test-contexts.jsonl": "238616ed66b7151fe237b4dddf3bd20dda6fe11d62d74a19d2c2cfd0113ac3c8",
    f"{STD_FROZEN}/manifest.json": "6b9d0a66aa46446a330301b00462c8e63b2f4ea63aa6d0a75ede47ef6a7bb701",
    f"{STD_FROZEN}/items.jsonl": "43d6fe0a4d88d856a9d9d18fe7bd1bdaa0da6d229ca6154dcdfc6575f8d0adaa",
    f"{STD_FROZEN}/pool-full.jsonl": "82bcd51f97886742659855e1f27e20f7bddccca231db81a4ce284c95f6467fd8",
    f"{STD_FROZEN}/pool-abbrev.jsonl": "9773050b66851582424e595a14c9ff2041a51d94b9cf0b703e5e7a7f212b0e2e",
    f"{INC_BUNDLE}/manifest.json": "e820574a5a290687d476cb38532aa3bd0b20e957f47772f23e0b205fc19eb287",
    f"{INC_BUNDLE}/weights.pt": "2807f3203dcdbf3866653b0f1df87d8afb8d35bd5d227be15e431c9ff650b1cc",
    f"{INC_FIXTURES}/meta.json": "e4e42ab88639a7900267f0c0436a6cc787bc0aba91f9974234a89fd123770d55",
    f"{INC_FIXTURES}/trajectories.jsonl": "b35199c570439640cb992fee81a8086774ee832b809784422b6a343abd54c34a",
    f"{INC_FIXTURES}/backspace_cases.jsonl": "1396c64ae2348b2e735bf94081954c5b419e78c17f36b6f7a0d2e5d077b7eebd",
    f"{JUDGED_NEWWORD}/rows.jsonl": "229cd2a75c3ed6c7c6ba96dffe2bb1c2191092dfa8d60d0c7f856f6c8cebb333",
    f"{JUDGED_COLLOQ}/rows.jsonl": "b2abbaeb0bc5991cce8e18b40d6698665235906db56141e3f91e9fc086a92c66",
    f"{NR_RUN}/summary.json": "064ff9bb2f330fa29a51c46ea177d518452ac0723a5004349271bbf24a0324a3",
    f"{NR_RUN}/public-r2-test-contexts.jsonl": "7f6a8fba9c6e5b4fd848a4560d84ebed2b583c5b70b4fed9983f82bb3dd87c9e",
    REUSED_ROWS["rs_p05_newword_test"]: "d8c55111d915495d51ba310fe4f50f0302b40e40ea04ea8a38d7fa1ece6278ac",
    REUSED_ROWS["rs_p05_colloq_r2_test"]: "aa51ee2ef619347556f1d4a2fe2ab7c1a63d2efb5d9551d8463a7b6bbd18afb3",
    REUSED_ROWS["rs_p05_public_r2_test"]: "817f7e248c255afb6c7ed5f3faf27266cb49f2903c1b31e73cb18c7c8e8d1f7a",
    REUSED_ROWS["c40_newword_test"]: "0a13206b32b81bde95f60db699a45489508b3f4181b10114e2ddef22875e3464",
    REUSED_ROWS["c40_colloq_r2_test"]: "9eccae3dd8acdf908d1e664e3edd0dd218b802c25e83702cd5b2fdd40c984856",
    REUSED_ROWS["c40_public_r2_test"]: "53f252e8359ee156454123013ffe4887878ebe275b7461baf70917277a7148ac",
    REUSED_ROWS["rs_p05_colloq_r2_dev"]: "22105dbfa4c01f0fea61235076e0f07013a8d3224131c60d395f81c6ffa243dc",
    REUSED_ROWS["rs_p05_public_r2_dev"]: "b29a4b0bc29cae2907b3cc8e20342f96994035834b3ab781089061d9774550d9",
    REUSED_ROWS["c40_colloq_r2_dev"]: "62d443d04e848c47834df0edeb9e4d8315ccb23c10f7229a62eb1d4bb0592b97",
    REUSED_ROWS["c40_public_r2_dev"]: "cae97eed6059476594e46c97c89883460de9d18278a8bb5ba35923970687426a",
    **{m["checkpoint"]: m["sha256"] for m in MODELS.values()},
}

COMMITTED = (
    PLAN,
    EN_PLAN,
    SCRIPT,
    "src/vimeml/benchmarks/zh_inc_kl_r2_confirm.py",
    "src/vimeml/deployment/zh_inc_search.py",
    "src/vimeml/benchmarks/zh_newword_reuse_confirm.py",
    "src/vimeml/benchmarks/newword_zh.py",
    "src/vimeml/benchmarks/pinyin_gen_zh.py",
    "src/vimeml/benchmarks/zh13_lm_scores.py",
    "src/vimeml/deployment/zh_search.py",
    "src/vimeml/deployment/zh_torch_backend.py",
    STANDARD_SCORER,
)


def _cluster_sign_flip_p(cluster_deltas, draws=DRAWS, seed=pg.SIGN_FLIP_SEED):
    vals = [v for v in cluster_deltas if v]
    if not vals:
        return 1.0
    observed = abs(sum(vals))
    rng = random.Random(seed)
    extreme = sum(abs(sum(v if rng.random() < 0.5 else -v for v in vals)) >= observed for _ in range(draws))
    return (extreme + 1) / (draws + 1)


def _check_online_pair(base_rows, cand_rows):
    if len(base_rows) != len(cand_rows):
        raise ValueError(f"online row count mismatch: {len(base_rows)} vs {len(cand_rows)}")
    for b, c in zip(base_rows, cand_rows):
        if (b["idx"], b["id"], b["kind"], b["input"]) != (c["idx"], c["id"], c["kind"], c["input"]):
            raise ValueError(f"online row alignment mismatch at idx={b['idx']} vs {c['idx']}")


def online_flips_paired(base_rows, cand_rows, include_cluster_ids=False):
    """Paired Flip >= 1c comparison on exact row-aligned online trajectories."""
    _check_online_pair(base_rows, cand_rows)
    base_flips = sum(int(r["flips_c1"]) for r in base_rows)
    cand_flips = sum(int(r["flips_c1"]) for r in cand_rows)
    base_trans = sum(int(r["transitions"]) for r in base_rows)
    cand_trans = sum(int(r["transitions"]) for r in cand_rows)
    if base_trans != cand_trans:
        raise ValueError(f"transition count mismatch: {base_trans} vs {cand_trans}")
    cluster_deltas = Counter()
    for b, c in zip(base_rows, cand_rows):
        cluster_deltas[b["id"]] += int(c["flips_c1"]) - int(b["flips_c1"])
    improved = sorted(cid for cid, d in cluster_deltas.items() if d < 0)
    worsened = sorted(cid for cid, d in cluster_deltas.items() if d > 0)
    net_flips = cand_flips - base_flips
    base_rate = 100.0 * base_flips / max(1, base_trans)
    cand_rate = 100.0 * cand_flips / max(1, cand_trans)
    out = {
        "inputs": len(base_rows),
        "clusters": len({r["id"] for r in base_rows}),
        "transitions": base_trans,
        "baseline_flips": base_flips,
        "candidate_flips": cand_flips,
        "net_flips": net_flips,
        "baseline_flip_rate": round(base_rate, 4),
        "candidate_flip_rate": round(cand_rate, 4),
        "diff_points": round(cand_rate - base_rate, 4),
        "improved_clusters": len(improved),
        "worsened_clusters": len(worsened),
        "p": _cluster_sign_flip_p(list(cluster_deltas.values())),
    }
    if include_cluster_ids:
        out["improved_cluster_ids"] = improved
        out["worsened_cluster_ids"] = worsened
    return out


def online_top1_paired(base_rows, cand_rows):
    """Paired final-keystroke Top-1 comparison on exact row-aligned online trajectories."""
    _check_online_pair(base_rows, cand_rows)
    gained = lost = 0
    cluster_deltas = Counter()
    for b, c in zip(base_rows, cand_rows):
        d = int(c["final_hit"]) - int(b["final_hit"])
        gained += d > 0
        lost += d < 0
        cluster_deltas[b["id"]] += d
    n = len(base_rows)
    base_hits = sum(int(r["final_hit"]) for r in base_rows)
    cand_hits = sum(int(r["final_hit"]) for r in cand_rows)
    return {
        "inputs": n,
        "clusters": len({r["id"] for r in base_rows}),
        "baseline_hits": base_hits,
        "candidate_hits": cand_hits,
        "baseline_top1": round(100.0 * base_hits / max(1, n), 4),
        "candidate_top1": round(100.0 * cand_hits / max(1, n), 4),
        "diff": round(100.0 * (gained - lost) / max(1, n), 4),
        "gained": gained,
        "lost": lost,
        "net": gained - lost,
        "p": _cluster_sign_flip_p(list(cluster_deltas.values())),
    }


def online_summary_table(rows):
    out = {}
    for kind in ("all",) + pg.KINDS:
        part = [r for r in rows if kind == "all" or r["kind"] == kind]
        if not part:
            continue
        trans = sum(int(r["transitions"]) for r in part)
        flips1 = sum(int(r["flips_c1"]) for r in part)
        flips2 = sum(int(r["flips_c2"]) for r in part)
        hits = sum(int(r["final_hit"]) for r in part)
        aba = sum(int(r["aba"]) for r in part)
        out[kind] = {
            "n": len(part),
            "hits": hits,
            "final_top1": round(100.0 * hits / max(1, len(part)), 2),
            "transitions": trans,
            "flips_c1": flips1,
            "flip_c1_pct": round(100.0 * flips1 / max(1, trans), 2),
            "flips_c2": flips2,
            "flip_c2_pct": round(100.0 * flips2 / max(1, trans), 2),
            "aba_pct": round(100.0 * aba / max(1, len(part)), 2),
            "mean_rows_key": round(sum(float(r["mean_rows"]) for r in part) / max(1, len(part)), 2),
        }
    return out


def decide(
    h1_flips,
    g1_online_top1,
    g2_colloq_full,
    g3_public_full,
    g4_nw_b_vs_rs,
    g4_nw_b_vs_c40,
    g5_nw_o_vs_rs,
    g6_std_vs_v1,
    g6_std_vs_rs,
):
    def _std_drop(comp):
        t = comp["top1"]
        return t["net"] < 0 and t["exact_mcnemar_p"] < ALPHA

    result = {
        "h1_online_flips_reduced": bool(h1_flips["net_flips"] < 0 and h1_flips["p"] < ALPHA),
        "g1_colloq_r2_online_top1_no_drop": not v2.significant_loss(g1_online_top1),
        "g2_colloq_r2_full_no_drop": not v2.significant_loss(g2_colloq_full),
        "g3_public_r2_full_no_drop": not v2.significant_loss(g3_public_full),
        "g4_newword_b_no_drop_vs_rs_p05": not v2.significant_loss(g4_nw_b_vs_rs),
        "g4_newword_b_above_c40": v2.significant_gain(g4_nw_b_vs_c40),
        "g5_newword_o_no_drop_vs_rs_p05": not v2.significant_loss(g5_nw_o_vs_rs),
        "g6_standard_blind_no_drop_vs_v1": not _std_drop(g6_std_vs_v1),
        "g6_standard_blind_no_drop_vs_rs_p05": not _std_drop(g6_std_vs_rs),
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
    for name in (COLLOQ_R2, PUBLIC_R2, NEWWORD_R2, STANDARD_NAME, "inc-kl-r2", "rs-p05", "colloq-c40"):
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
    """Verify portable zh_inc_search reproduces all 72 incremental trajectories and 10 backspace cases."""
    from vimeml.deployment import zh_search as zs, zh_v1
    from vimeml.deployment.zh_torch_backend import ModelBatchBackend
    from vimeml.posttraining.zh_readings import ReadingTable

    root = Path(root)
    lm = zh_v1.BundleLMZh(root / INC_BUNDLE)
    model, sp = lm.model.float().eval(), lm.processor
    cont_id = zis.resolve_cont_id(sp)
    if cont_id != CONT_ID_EXPECTED:
        raise SystemExit(f"Expected CONT_ID={CONT_ID_EXPECTED}, got {cont_id}")
    backend = ModelBatchBackend(model, "cpu")
    table = ReadingTable(str(root / v2.READINGS))
    index = zs.Index(sp, table)
    char_map, _, valid_syls, valid_inits = zis.build_char_spellings_map(table)

    wanted = {"inc_kl_r2_cons_s6", "inc_kl_r2_cons_s7"}
    traj_checked = traj_mismatched = 0
    for row in pg.read_jsonl(root / INC_FIXTURES / "trajectories.jsonl"):
        pname = row["policy"]
        if pname not in wanted:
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
    for row in pg.read_jsonl(root / INC_FIXTURES / "backspace_cases.jsonl"):
        pname = row["policy"]
        if pname not in wanted:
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

    passed = (cont_id == CONT_ID_EXPECTED and traj_checked == 72 and traj_mismatched == 0
              and bs_checked == 10 and bs_failed == 0)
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
        for t in range(1, len(keys) + 1):
            p, st = dec.step(keys[:t])
            preds.append(p)
            row_counts.append(st["decode_rows"])
        tm = zis.trajectory_metrics(gold, preds)
        # Store counts/flags only (no benchmark text or candidate text).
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


def _merge_online_shards(root, shard_dirs, out_dir):
    rows = []
    metas = []
    for sd in shard_dirs:
        metas.append(json.loads((root / sd / "meta.json").read_text(encoding="utf-8")))
        rows.extend(pg.read_jsonl(root / sd / "rows.jsonl"))
    rows.sort(key=lambda r: int(r["idx"]))
    expected = metas[0]["total_inputs"]
    if len(rows) != expected or [int(r["idx"]) for r in rows] != list(range(expected)):
        raise ValueError(f"merged online shards incomplete for {out_dir}: {len(rows)} vs {expected}")
    dest = root / out_dir
    dest.mkdir(parents=True, exist_ok=True)
    with open(dest / "rows.jsonl", "w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {
        "model": metas[0]["model"],
        "policy": metas[0]["policy"],
        "checkpoint_sha256": metas[0]["checkpoint_sha256"],
        "cont_id": metas[0]["cont_id"],
        "inputs": len(rows),
        "shards": len(shard_dirs),
        "seconds_max_shard": max(m["seconds"] for m in metas),
        "table": online_summary_table(rows),
    }
    (dest / "meta.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    return rows, summary


def _std_compare(root, dir_a, dir_b, out_path):
    cmd = [
        sys.executable, "-I", "-X", "utf8", str(root / STANDARD_SCORER),
        "compare", str(dir_a), str(dir_b), str(out_path),
    ]
    done = subprocess.run(cmd, check=False)
    if done.returncode:
        raise RuntimeError(f"score_standard_ime_zh compare failed: {dir_a} vs {dir_b}")
    return json.loads(Path(out_path).read_text(encoding="utf-8"))


def _std_summary(path):
    s = json.loads((Path(path) / "summary.json").read_text(encoding="utf-8"))
    return {"all": s["all"], "by_source": s["by_source"], "fallbacks": s["fallbacks"]}


def run(root, device="cuda", preflight_only=False, descriptive=True):
    root = Path(root)
    check_identities(root, descriptive=descriptive)
    plan = check_committed(root)
    ledger = root / BASE / "consumption.json"
    record = json.loads(ledger.read_text(encoding="utf-8")) if ledger.exists() else {
        "benchmarks": [
            f"{COLLOQ_R2} test (second opening)",
            f"{PUBLIC_R2} test (second opening)",
            f"{NEWWORD_R2} test (second opening)",
            f"{STANDARD_NAME} blind",
        ],
        "candidate": "inc-kl-r2",
        "baseline": "rs-p05",
        "attempts": [],
    }
    if any(a["status"] == "finished" for a in record["attempts"]):
        raise SystemExit("the inc-kl-r2 confirmation already finished; it is not rerun")

    (root / BASE).mkdir(parents=True, exist_ok=True)
    out = root / BASE / f"run-{len(list((root / BASE).glob('run-*'))) + 1:02d}"
    out.mkdir()
    rel_out = out.relative_to(root).as_posix()

    # Step 2: Preflight (development + golden fixtures only; test/blind unopened).
    golden = _run_golden_fixture_check(root)
    preflight_tasks = [
        {
            "task": "full",
            "model": "inc-kl-r2",
            "frozen": NEWWORD_R1_FROZEN,
            "out": f"{rel_out}/preflight-newword-development",
            "split": "development",
            "contexts": None,
            "plan": None,
        },
        {
            "task": "full",
            "model": "inc-kl-r2",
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

    # Step 4: Core confirmation tasks (full-decode inc-kl-r2, Standard blind full, online cons_s7).
    core_tasks = [
        {"task": "full", "model": "inc-kl-r2", "frozen": NEWWORD_R2_FROZEN,
         "out": f"{rel_out}/inc-kl-r2-newword-test", "split": "test", "contexts": str(nw_test_ctx), "plan": plan},
        {"task": "full", "model": "inc-kl-r2", "frozen": COLLOQ_R2_FROZEN,
         "out": f"{rel_out}/inc-kl-r2-colloq-r2-test", "split": "test", "contexts": str(col_test_ctx), "plan": plan},
        {"task": "full", "model": "inc-kl-r2", "frozen": PUBLIC_R2_FROZEN,
         "out": f"{rel_out}/inc-kl-r2-public-r2-test", "split": "test", "contexts": str(pub_test_ctx), "plan": plan},
        {"task": "standard", "model": "zh-v1", "track": "full", "name": "vimeml-tiny-zh-v1",
         "out": f"{rel_out}/std-zh-v1-full-blind", "plan": plan},
        {"task": "standard", "model": "rs-p05", "track": "full", "name": "rs-p05",
         "out": f"{rel_out}/std-rs-p05-full-blind", "plan": plan},
        {"task": "standard", "model": "inc-kl-r2", "track": "full", "name": "inc-kl-r2",
         "out": f"{rel_out}/std-inc-kl-r2-full-blind", "plan": plan},
    ]
    online_core_specs = [
        ("rs-p05", "rsp05_cons_s7", "online-rsp05-cons-s7-colloq-r2-test"),
        ("inc-kl-r2", "inc_kl_r2_cons_s7", "online-inc-kl-r2-cons-s7-colloq-r2-test"),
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

    on_rs_s7_rows, on_rs_s7_meta = _merge_online_shards(
        root,
        [f"{rel_out}/online-rsp05-cons-s7-colloq-r2-test-s{si}" for si in range(n_shards)],
        f"{rel_out}/online-rsp05-cons-s7-colloq-r2-test",
    )
    on_inc_s7_rows, on_inc_s7_meta = _merge_online_shards(
        root,
        [f"{rel_out}/online-inc-kl-r2-cons-s7-colloq-r2-test-s{si}" for si in range(n_shards)],
        f"{rel_out}/online-inc-kl-r2-cons-s7-colloq-r2-test",
    )

    lam = v2.LAMBDA
    nw_records = znr._strip_newword_records(root, NEWWORD_R2_FROZEN, "test")
    nw_c40 = pg.read_jsonl(root / REUSED_ROWS["c40_newword_test"])
    nw_rs = pg.read_jsonl(root / REUSED_ROWS["rs_p05_newword_test"])
    nw_inc = pg.read_jsonl(out / "inc-kl-r2-newword-test/rows.jsonl")
    col_c40 = pg.read_jsonl(root / REUSED_ROWS["c40_colloq_r2_test"])
    col_rs = pg.read_jsonl(root / REUSED_ROWS["rs_p05_colloq_r2_test"])
    col_inc = pg.read_jsonl(out / "inc-kl-r2-colloq-r2-test/rows.jsonl")
    pub_c40 = pg.read_jsonl(root / REUSED_ROWS["c40_public_r2_test"])
    pub_rs = pg.read_jsonl(root / REUSED_ROWS["rs_p05_public_r2_test"])
    pub_inc = pg.read_jsonl(out / "inc-kl-r2-public-r2-test/rows.jsonl")

    h1_flips = online_flips_paired(on_rs_s7_rows, on_inc_s7_rows, include_cluster_ids=True)
    g1_online_top1 = online_top1_paired(on_rs_s7_rows, on_inc_s7_rows)
    g2_colloq_full = znr._pinyin_paired(col_rs, col_inc, lam)
    g3_public_full = znr._pinyin_paired(pub_rs, pub_inc, lam)
    g4_nw_b_vs_rs = znr._newword_paired(
        znr._newword_filter(nw_rs, nw_records, ("b",)),
        znr._newword_filter(nw_inc, nw_records, ("b",)),
        nw_records, lam, N.top1,
    )
    g4_nw_b_vs_c40 = znr._newword_paired(
        znr._newword_filter(nw_c40, nw_records, ("b",)),
        znr._newword_filter(nw_inc, nw_records, ("b",)),
        nw_records, lam, N.top1,
    )
    g5_nw_o_vs_rs = znr._newword_paired(
        znr._newword_filter(nw_rs, nw_records, ("o",)),
        znr._newword_filter(nw_inc, nw_records, ("o",)),
        nw_records, lam, N.top1,
    )
    g6_std_vs_v1 = _std_compare(
        root, out / "std-zh-v1-full-blind", out / "std-inc-kl-r2-full-blind", out / "compare-std-inc-vs-v1-full.json"
    )
    g6_std_vs_rs = _std_compare(
        root, out / "std-rs-p05-full-blind", out / "std-inc-kl-r2-full-blind", out / "compare-std-inc-vs-rs-full.json"
    )

    decision = decide(
        h1_flips, g1_online_top1, g2_colloq_full, g3_public_full,
        g4_nw_b_vs_rs, g4_nw_b_vs_c40, g5_nw_o_vs_rs, g6_std_vs_v1, g6_std_vs_rs,
    )
    result = {
        "candidate": "inc-kl-r2",
        "baseline": "rs-p05 (deployed vimeml-zh-v2-20m)",
        "plan": plan,
        "opening": "second opening of r2 test splits (first was rs-p05 on 2026-12-08)",
        "settings": {
            "full_decode": {"mode": v2.MODE, "beam": v2.BEAM, "topk": v2.TOPK, "lambda": lam, "prior": "self"},
            "online_primary": {
                "baseline_policy": "rsp05_cons_s7",
                "candidate_policy": "inc_kl_r2_cons_s7",
                "cont_id": CONT_ID_EXPECTED,
                "cont_bias": -0.6,
                "hysteresis_eta": 0.6,
                "commit_margin": 0.8,
                "max_active_syls": 7,
                "min_lookahead_syls": 3,
                "allow_forced_commit": False,
                "warm_beam": True,
            },
        },
        "decision": decision,
        "h1": h1_flips,
        "guards": {
            "g1_colloq_r2_online_top1_vs_rs_p05": g1_online_top1,
            "g2_colloq_r2_full_vs_rs_p05": g2_colloq_full,
            "g3_public_r2_full_vs_rs_p05": g3_public_full,
            "g4_newword_b_vs_rs_p05": g4_nw_b_vs_rs,
            "g4_newword_b_vs_c40": g4_nw_b_vs_c40,
            "g5_newword_o_vs_rs_p05": g5_nw_o_vs_rs,
            "g6_standard_blind_full_vs_v1": g6_std_vs_v1,
            "g6_standard_blind_full_vs_rs_p05": g6_std_vs_rs,
        },
        "table": {
            "online_colloq_r2_test_cons_s7": {
                "rs-p05": on_rs_s7_meta["table"],
                "inc-kl-r2": on_inc_s7_meta["table"],
            },
            "colloq_r2_test_full": {
                "c40": znr._pinyin_table(col_c40, lam),
                "rs-p05": znr._pinyin_table(col_rs, lam),
                "inc-kl-r2": znr._pinyin_table(col_inc, lam),
            },
            "public_r2_test_full": {
                "c40": znr._pinyin_table(pub_c40, lam),
                "rs-p05": znr._pinyin_table(pub_rs, lam),
                "inc-kl-r2": znr._pinyin_table(pub_inc, lam),
            },
            "newword_test_full": {
                m: {g: znr._newword_stats(znr._newword_filter(rs, nw_records, ss), nw_records, lam)
                    for g, ss in znr.SUBSETS.items()}
                for m, rs in (("c40", nw_c40), ("rs-p05", nw_rs), ("inc-kl-r2", nw_inc))
            },
            "standard_blind_full": {
                "zh-v1": _std_summary(out / "std-zh-v1-full-blind"),
                "rs-p05": _std_summary(out / "std-rs-p05-full-blind"),
                "inc-kl-r2": _std_summary(out / "std-inc-kl-r2-full-blind"),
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
            {"task": "full", "model": "inc-kl-r2-s2", "frozen": NEWWORD_R2_FROZEN,
             "out": f"{rel_out}/inc-kl-r2-s2-newword-test", "split": "test", "contexts": str(nw_test_ctx), "plan": plan},
            {"task": "full", "model": "inc-kl-r2-s2", "frozen": COLLOQ_R2_FROZEN,
             "out": f"{rel_out}/inc-kl-r2-s2-colloq-r2-test", "split": "test", "contexts": str(col_test_ctx), "plan": plan},
            {"task": "full", "model": "inc-kl-r2-s2", "frozen": PUBLIC_R2_FROZEN,
             "out": f"{rel_out}/inc-kl-r2-s2-public-r2-test", "split": "test", "contexts": str(pub_test_ctx), "plan": plan},
            {"task": "full", "model": "inc-kl-r2", "frozen": COLLOQ_R2_FROZEN,
             "out": f"{rel_out}/inc-kl-r2-colloq-r2-development", "split": "development", "contexts": None, "plan": None},
            {"task": "full", "model": "inc-kl-r2", "frozen": PUBLIC_R2_FROZEN,
             "out": f"{rel_out}/inc-kl-r2-public-r2-development", "split": "development", "contexts": None, "plan": None},
            {"task": "full", "model": "inc-kl-r2-s2", "frozen": COLLOQ_R2_FROZEN,
             "out": f"{rel_out}/inc-kl-r2-s2-colloq-r2-development", "split": "development", "contexts": None, "plan": None},
            {"task": "full", "model": "inc-kl-r2-s2", "frozen": PUBLIC_R2_FROZEN,
             "out": f"{rel_out}/inc-kl-r2-s2-public-r2-development", "split": "development", "contexts": None, "plan": None},
            {"task": "standard", "model": "inc-kl-r2-s2", "track": "full", "name": "inc-kl-r2-s2",
             "out": f"{rel_out}/std-inc-kl-r2-s2-full-blind", "plan": plan},
            {"task": "standard", "model": "zh-v1", "track": "abbrev", "name": "vimeml-tiny-zh-v1",
             "out": f"{rel_out}/std-zh-v1-abbrev-blind", "plan": plan},
            {"task": "standard", "model": "rs-p05", "track": "abbrev", "name": "rs-p05",
             "out": f"{rel_out}/std-rs-p05-abbrev-blind", "plan": plan},
            {"task": "standard", "model": "inc-kl-r2", "track": "abbrev", "name": "inc-kl-r2",
             "out": f"{rel_out}/std-inc-kl-r2-abbrev-blind", "plan": plan},
            {"task": "standard", "model": "inc-kl-r2-s2", "track": "abbrev", "name": "inc-kl-r2-s2",
             "out": f"{rel_out}/std-inc-kl-r2-s2-abbrev-blind", "plan": plan},
        ]
        online_desc_specs = [
            ("rs-p05", "rsp05_cons_s6", "online-rsp05-cons-s6-colloq-r2-test"),
            ("inc-kl-r2", "inc_kl_r2_cons_s6", "online-inc-kl-r2-cons-s6-colloq-r2-test"),
            ("inc-kl-r2-s2", "inc_kl_r2_cons_s7", "online-inc-kl-r2-s2-cons-s7-colloq-r2-test"),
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

        on_rs_s6_rows, on_rs_s6_meta = _merge_online_shards(
            root,
            [f"{rel_out}/online-rsp05-cons-s6-colloq-r2-test-s{si}" for si in range(n_shards)],
            f"{rel_out}/online-rsp05-cons-s6-colloq-r2-test",
        )
        on_inc_s6_rows, on_inc_s6_meta = _merge_online_shards(
            root,
            [f"{rel_out}/online-inc-kl-r2-cons-s6-colloq-r2-test-s{si}" for si in range(n_shards)],
            f"{rel_out}/online-inc-kl-r2-cons-s6-colloq-r2-test",
        )
        on_s2_s7_rows, on_s2_s7_meta = _merge_online_shards(
            root,
            [f"{rel_out}/online-inc-kl-r2-s2-cons-s7-colloq-r2-test-s{si}" for si in range(n_shards)],
            f"{rel_out}/online-inc-kl-r2-s2-cons-s7-colloq-r2-test",
        )

        nw_s2 = pg.read_jsonl(out / "inc-kl-r2-s2-newword-test/rows.jsonl")
        col_s2 = pg.read_jsonl(out / "inc-kl-r2-s2-colloq-r2-test/rows.jsonl")
        pub_s2 = pg.read_jsonl(out / "inc-kl-r2-s2-public-r2-test/rows.jsonl")
        col_rs_d = pg.read_jsonl(root / REUSED_ROWS["rs_p05_colloq_r2_dev"])
        col_c40_d = pg.read_jsonl(root / REUSED_ROWS["c40_colloq_r2_dev"])
        col_inc_d = pg.read_jsonl(out / "inc-kl-r2-colloq-r2-development/rows.jsonl")
        col_s2_d = pg.read_jsonl(out / "inc-kl-r2-s2-colloq-r2-development/rows.jsonl")
        pub_rs_d = pg.read_jsonl(root / REUSED_ROWS["rs_p05_public_r2_dev"])
        pub_c40_d = pg.read_jsonl(root / REUSED_ROWS["c40_public_r2_dev"])
        pub_inc_d = pg.read_jsonl(out / "inc-kl-r2-public-r2-development/rows.jsonl")
        pub_s2_d = pg.read_jsonl(out / "inc-kl-r2-s2-public-r2-development/rows.jsonl")

        desc = {
            "online_cons_s6_colloq_r2_test": {
                "table": {"rs-p05": on_rs_s6_meta["table"], "inc-kl-r2": on_inc_s6_meta["table"]},
                "flips_paired": online_flips_paired(on_rs_s6_rows, on_inc_s6_rows),
                "top1_paired": online_top1_paired(on_rs_s6_rows, on_inc_s6_rows),
            },
            "online_s2_cons_s7_colloq_r2_test": {
                "table": on_s2_s7_meta["table"],
                "flips_vs_rs_p05": online_flips_paired(on_rs_s7_rows, on_s2_s7_rows),
                "top1_vs_rs_p05": online_top1_paired(on_rs_s7_rows, on_s2_s7_rows),
            },
            "full_vs_c40": {
                "colloq_r2_test": {
                    "inc-kl-r2": znr._pinyin_paired(col_c40, col_inc, lam),
                    "inc-kl-r2-s2": znr._pinyin_paired(col_c40, col_s2, lam),
                },
                "public_r2_test": {
                    "inc-kl-r2": znr._pinyin_paired(pub_c40, pub_inc, lam),
                    "inc-kl-r2-s2": znr._pinyin_paired(pub_c40, pub_s2, lam),
                },
            },
            "full_s2_vs_rs_p05": {
                "colloq_r2_test": znr._pinyin_paired(col_rs, col_s2, lam),
                "public_r2_test": znr._pinyin_paired(pub_rs, pub_s2, lam),
                "newword_test_b": znr._newword_paired(
                    znr._newword_filter(nw_rs, nw_records, ("b",)),
                    znr._newword_filter(nw_s2, nw_records, ("b",)),
                    nw_records, lam, N.top1,
                ),
                "newword_test_o": znr._newword_paired(
                    znr._newword_filter(nw_rs, nw_records, ("o",)),
                    znr._newword_filter(nw_s2, nw_records, ("o",)),
                    nw_records, lam, N.top1,
                ),
            },
            "newword_test_s2_table": {
                g: znr._newword_stats(znr._newword_filter(nw_s2, nw_records, ss), nw_records, lam)
                for g, ss in znr.SUBSETS.items()
            },
            "colloq_r2_test_s2_table": znr._pinyin_table(col_s2, lam),
            "public_r2_test_s2_table": znr._pinyin_table(pub_s2, lam),
            "r2_development": {
                "colloq_r2": {
                    "c40": znr._pinyin_table(col_c40_d, lam),
                    "rs-p05": znr._pinyin_table(col_rs_d, lam),
                    "inc-kl-r2": znr._pinyin_table(col_inc_d, lam),
                    "inc-kl-r2-s2": znr._pinyin_table(col_s2_d, lam),
                },
                "public_r2": {
                    "c40": znr._pinyin_table(pub_c40_d, lam),
                    "rs-p05": znr._pinyin_table(pub_rs_d, lam),
                    "inc-kl-r2": znr._pinyin_table(pub_inc_d, lam),
                    "inc-kl-r2-s2": znr._pinyin_table(pub_s2_d, lam),
                },
            },
            "standard_blind": {
                "full_s2": _std_summary(out / "std-inc-kl-r2-s2-full-blind"),
                "full_s2_vs_v1": _std_compare(
                    root, out / "std-zh-v1-full-blind", out / "std-inc-kl-r2-s2-full-blind",
                    out / "compare-std-s2-vs-v1-full.json",
                ),
                "full_s2_vs_rs_p05": _std_compare(
                    root, out / "std-rs-p05-full-blind", out / "std-inc-kl-r2-s2-full-blind",
                    out / "compare-std-s2-vs-rs-full.json",
                ),
                "full_rs_p05_vs_v1": _std_compare(
                    root, out / "std-zh-v1-full-blind", out / "std-rs-p05-full-blind",
                    out / "compare-std-rs-vs-v1-full.json",
                ),
                "abbrev": {
                    "zh-v1": _std_summary(out / "std-zh-v1-abbrev-blind"),
                    "rs-p05": _std_summary(out / "std-rs-p05-abbrev-blind"),
                    "inc-kl-r2": _std_summary(out / "std-inc-kl-r2-abbrev-blind"),
                    "inc-kl-r2-s2": _std_summary(out / "std-inc-kl-r2-s2-abbrev-blind"),
                },
                "abbrev_inc_vs_v1": _std_compare(
                    root, out / "std-zh-v1-abbrev-blind", out / "std-inc-kl-r2-abbrev-blind",
                    out / "compare-std-inc-vs-v1-abbrev.json",
                ),
                "abbrev_inc_vs_rs_p05": _std_compare(
                    root, out / "std-rs-p05-abbrev-blind", out / "std-inc-kl-r2-abbrev-blind",
                    out / "compare-std-inc-vs-rs-abbrev.json",
                ),
            },
        }
        (out / "descriptive.json").write_text(json.dumps(desc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    return result
