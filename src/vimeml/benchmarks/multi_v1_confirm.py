"""Preregistered one-shot trilingual confirmation runner for vimeml-multi-v1.

Plan: docs/zh-CN/multi/benchmarks/confirmation-multi-v1-plan.md (mirrored in docs/multi/benchmarks/).
Candidate releases (32K Unigram vocabulary):
  - vimeml-multi-v1-1b:   multi-1b-32k (1.04B Arch2Decoder)
  - vimeml-multi-v1-200m: multi-200m-32k-kd (candidate), with multi-200m-32k as preregistered fallback

Confirmation opens six test/blind benchmarks once after development preflight passes:
  1. ZH public pinyin generation:    ime-pinyin-zh-v1-r2 test (3,372 inputs)
  2. ZH colloquial pinyin generation: ime-pinyin-zh-colloq-v1-r2 test (4,710 inputs)
  3. ZH Standard IME rerank:          ime-standard-zh-v1-r1 blind (full 1,445 + abbrev 971)
  4. JA public kana generation+merge: ime-kana-ja-v1 test (600 items, 59 clusters)
  5. JA colloquial kana gen+merge:    ime-kana-ja-colloq-v1 test (600 items, 600 items)
  6. EN next-word/prefix/KSR:         ime-en-v1 test (400 items: 200 web + 200 colloq)
"""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import queue
import subprocess
import sys
import time

from vimeml.benchmarks import statistics as stats
from vimeml.training.data import file_sha, write_json

ALPHA = 0.05
BEAM = 16
TOPK = 10
LAMBDA = 1.6
DRAWS = 20000

PLAN = "docs/zh-CN/multi/benchmarks/confirmation-multi-v1-plan.md"
EN_PLAN = "docs/multi/benchmarks/confirmation-multi-v1-plan.md"
SCRIPT = "scripts/multi/benchmarks/confirm_multi_v1.py"
BASE = "outputs/benchmarks/multi-v1-confirmation"

TOKENIZER = "artifacts/tokenizers/multi-v1/multi-unigram-32768/tokenizer.model"
TOKENIZER_SHA256 = "f723e6a5727b374a3acc3892943e124b5efd9c09c8c0a781a61a9e7c03dab17e"
KANA_INDEX = "outputs/multi-v1/kana-index-v32768.json"
KANA_INDEX_SHA256 = "9724d8aa6f9681c9f11aa6773b66a9dde399be7311ea0214eb3609d54ce3389d"
ZH_READINGS = "outputs/zh-readings/dict/vime_pinyin.dict.yaml"
ZH_READINGS_SHA256 = "3a1654cd5ce20ecacd88046186c34ad87e748a494f7078f23c1ad15492eb0c8a"

ZH_V1_MODEL = "artifacts/models/tiny-zh13-12k-fresh-s1-d384-l9/final.pt"
ZH_V1_MODEL_SHA256 = "44c423a1e7cb0e32161afc94d6167cabb439a3d25fd9de6d1fbb150a927542d4"
ZH_V1_TOKENIZER = "artifacts/tokenizers/zh-v13/zh-unigram-12288/tokenizer.model"
ZH_V1_TOKENIZER_SHA256 = "68bd37c45bcb018b32b2eef5b241561ab5b6dc1b77c1c3aadcc1b41c4bf47e5a"

PUBLIC_R2_FROZEN = "outputs/benchmarks/ime-pinyin-zh-v1/frozen-r2"
COLLOQ_R2_FROZEN = "outputs/benchmarks/ime-pinyin-zh-colloq-v1/frozen-r2"
STD_FROZEN = "outputs/benchmarks/ime-standard-zh-v1/frozen-r1"
EN_BENCH = "outputs/benchmarks/ime-en-v1"
ZH_NR_BASE = "outputs/benchmarks/zh-newword-reuse-confirmation"
JA_GEN_BASE = "outputs/benchmarks/ja-gen-confirmation"
JA_200M_BASE = "outputs/benchmarks/ja-v6-200m-confirmation"

MODELS = {
    "1b": {
        "arm": "multi-1b-32k",
        "release": "vimeml-multi-v1-1b",
        "checkpoint": "artifacts/models/multi-1b-32k/final.pt",
        "sha256": "0a5d2228e3ad4d6d4abcdf99f4061c16d17a94f8797829d4ba859bd29d06f91e",
    },
    "200m-kd": {
        "arm": "multi-200m-32k-kd",
        "release": "vimeml-multi-v1-200m",
        "checkpoint": "artifacts/models/multi-200m-32k-kd/final.pt",
        "sha256": "ed0b9af1925c1386e0c222721def992ac786c6b90cf83223170912879ecafedd",
    },
    "200m-ce": {
        "arm": "multi-200m-32k",
        "release": "vimeml-multi-v1-200m",
        "checkpoint": "artifacts/models/multi-200m-32k/final.pt",
        "sha256": "086d762bb1129b89c00102f0137a11d9e5e0f2e4a0e1192b189ae23973db4870",
    },
}

JUDGED_DEV = {
    "1b": {
        "zh_standard_full_top1": 1386,
        "ja_kana_lenient": 546,
        "ja_kana_exact": 450,
        "en_ksr": 67.15,
    },
    "200m-kd": {
        "zh_standard_full_top1": 1388,
        "ja_kana_lenient": 537,
        "ja_kana_exact": 437,
        "en_ksr": 61.84,
    },
}
PREFLIGHT_STD_TOL = 2
PREFLIGHT_JA_TOL = 3
PREFLIGHT_EN_TOL = 0.05

BASE_SHA256 = {
    TOKENIZER: TOKENIZER_SHA256,
    KANA_INDEX: KANA_INDEX_SHA256,
    ZH_READINGS: ZH_READINGS_SHA256,
    ZH_V1_MODEL: ZH_V1_MODEL_SHA256,
    ZH_V1_TOKENIZER: ZH_V1_TOKENIZER_SHA256,
    **{m["checkpoint"]: m["sha256"] for m in MODELS.values()},
    f"{PUBLIC_R2_FROZEN}/manifest.json": "1561cfbcbd2f858e886a3e67a400a84d78a3ef4e4412cdf27b2ce727ff17750e",
    f"{COLLOQ_R2_FROZEN}/manifest.json": "6018542bc5862d4df8be9e98f1790b70828e5611368900b9098b86d6dac97630",
    f"{COLLOQ_R2_FROZEN}/test-contexts.jsonl": "db72f0514bf9d9c3f03486971a1977d54d10f112b55cc27ab110799fdaf8414c",
    f"{STD_FROZEN}/manifest.json": "6b9d0a66aa46446a330301b00462c8e63b2f4ea63aa6d0a75ede47ef6a7bb701",
    f"{STD_FROZEN}/items.jsonl": "43d6fe0a4d88d856a9d9d18fe7bd1bdaa0da6d229ca6154dcdfc6575f8d0adaa",
    f"{STD_FROZEN}/pool-full.jsonl": "82bcd51f97886742659855e1f27e20f7bddccca231db81a4ce284c95f6467fd8",
    f"{STD_FROZEN}/pool-abbrev.jsonl": "9773050b66851582424e595a14c9ff2041a51d94b9cf0b703e5e7a7f212b0e2e",
    f"{EN_BENCH}/manifest.json": "f525f538ab76139ae3755abf3e8b4b2e72ccec808bba315defd188ea818cdb26",
    f"{EN_BENCH}/development/evaluation_items.json": "e2a1eeeb8bd354a04b184f7936fc87e209fb95cd56560605862cca05fc277b01",
    f"{EN_BENCH}/test/evaluation_items.json": "2724091e374421b72120c56a2aa8e41a6524ed82ecf9e3c0128a376c6f3e74af",
    f"{ZH_NR_BASE}/run-01/summary.json": "064ff9bb2f330fa29a51c46ea177d518452ac0723a5004349271bbf24a0324a3",
    f"{ZH_NR_BASE}/run-01/public-r2-test-contexts.jsonl": "7f6a8fba9c6e5b4fd848a4560d84ebed2b583c5b70b4fed9983f82bb3dd87c9e",
    f"{ZH_NR_BASE}/run-01/rs-p05-public-r2-test/rows.jsonl": "817f7e248c255afb6c7ed5f3faf27266cb49f2903c1b31e73cb18c7c8e8d1f7a",
    f"{ZH_NR_BASE}/run-01/rs-p05-colloq-r2-test/rows.jsonl": "aa51ee2ef619347556f1d4a2fe2ab7c1a63d2efb5d9551d8463a7b6bbd18afb3",
    f"{ZH_NR_BASE}/run-01/c40-public-r2-test/rows.jsonl": "53f252e8359ee156454123013ffe4887878ebe275b7461baf70917277a7148ac",
    f"{ZH_NR_BASE}/run-01/c40-colloq-r2-test/rows.jsonl": "9eccae3dd8acdf908d1e664e3edd0dd218b802c25e83702cd5b2fdd40c984856",
    f"{JA_GEN_BASE}/run-01/summary.json": "b7e098bff3bf04af74934b857662ecb87882371238e320bdc7af9db32c6fb044",
    f"{JA_200M_BASE}/run-01/summary.json": "8cfaa43b32a266641ead36937a601cce7bc4794b92ab58f15805b9e310be16ff",
    f"{JA_200M_BASE}/run-01/200m-kana-test/kana-test-rows.jsonl": "178a13cb65004d8da48c70ad93a4731803281265ad788fa47c519fd256d25258",
    f"{JA_200M_BASE}/run-01/200m-colloq-test/kana-test-rows.jsonl": "8b337d129610ac43ff307af433ce3ed771337a7e3bd95d1da5ee33b3e8b13d7b",
}

COMMITTED = (
    PLAN,
    EN_PLAN,
    SCRIPT,
    "src/vimeml/benchmarks/multi_v1_confirm.py",
    "src/vimeml/deployment/multi_v1.py",
    "src/vimeml/benchmarks/zh13_lm_scores.py",
    "src/vimeml/training/zh_desktop.py",
    "scripts/zh/benchmarks/score_standard_ime_zh.py",
    "scripts/zh/benchmarks/contexts_pinyin_ime_zh.py",
    "src/vimeml/benchmarks/pinyin_gen_zh.py",
    "src/vimeml/benchmarks/kana_gen_ja.py",
    "src/vimeml/benchmarks/ja_gen_confirm.py",
    "src/vimeml/benchmarks/ja_v6_200m_confirm.py",
)

BENCHMARKS_IN_PLAN = (
    "ime-pinyin-zh-v1-r2",
    "ime-pinyin-zh-colloq-v1-r2",
    "ime-standard-zh-v1-r1",
    "ime-kana-ja-v1",
    "ime-kana-ja-colloq-v1",
    "ime-en-v1",
)


def significant_gain(test):
    """Return True when the paired difference is strictly positive at two-sided p < 0.05."""
    return test["diff"] > 0 and test["p"] < ALPHA


def significant_loss(test):
    """Return True when the paired difference is strictly negative at two-sided p < 0.05."""
    return test["diff"] < 0 and test["p"] < ALPHA


def evaluate_200m_gates(zh_pub_vs_rs, zh_col_vs_rs, zh_std_vs_v1, ja_kana_vs_v42, ja_kana_vs_c40, ja_col_vs_c40,
                        en_vs_zero, en_summary):
    """Evaluate all seven external release gates for a 200M trilingual arm."""
    ksr = float(en_summary["overall"]["ksr"])
    return {
        "zh_public_not_below_zh_v2_20m": not significant_loss(zh_pub_vs_rs),
        "zh_colloq_not_below_zh_v2_20m": not significant_loss(zh_col_vs_rs),
        "zh_standard_not_below_zh_v1": not significant_loss(zh_std_vs_v1),
        "ja_kana_above_v42": significant_gain(ja_kana_vs_v42),
        "ja_kana_not_below_ja_v6_20m": not significant_loss(ja_kana_vs_c40),
        "ja_colloq_not_below_ja_v6_20m": not significant_loss(ja_col_vs_c40),
        "en_ksr_positive": ksr >= 50.0 and significant_gain(en_vs_zero),
    }


def decide(tests_1b, tests_200m_kd, tests_200m_ce, kd_vs_ce, en_summary_kd, en_summary_ce):
    """Apply the preregistered trilingual decision tree for vimeml-multi-v1-1b and -200m."""
    p_1b = {
        "h1_zh_pinyin": significant_gain(tests_1b["h1_zh_pinyin"]),
        "h1_ja_kana_vs_v42": significant_gain(tests_1b["h1_ja_kana_vs_v42"]),
        "h1_en_ksr": significant_gain(tests_1b["h1_en_ksr"]),
        "guard_zh_public_vs_zh_v2_20m": not significant_loss(tests_1b["guard_zh_public_vs_zh_v2_20m"]),
        "guard_zh_colloq_vs_zh_v2_20m": not significant_loss(tests_1b["guard_zh_colloq_vs_zh_v2_20m"]),
        "guard_zh_standard_vs_zh_v1": not significant_loss(tests_1b["guard_zh_standard_vs_zh_v1"]),
        "guard_ja_kana_vs_ja_v6_20m": not significant_loss(tests_1b["guard_ja_kana_vs_ja_v6_20m"]),
        "guard_ja_colloq_vs_ja_v6_20m": not significant_loss(tests_1b["guard_ja_colloq_vs_ja_v6_20m"]),
        "guard_ja_kana_vs_200m_ce": not significant_loss(tests_1b["guard_ja_kana_vs_200m_ce"]),
        "guard_ja_colloq_vs_200m_ce": not significant_loss(tests_1b["guard_ja_colloq_vs_200m_ce"]),
    }
    passed_1b = all(p_1b.values())
    claims_1b = {
        "h2_zh_public_over_zh_v2_20m": significant_gain(tests_1b["guard_zh_public_vs_zh_v2_20m"]) if passed_1b else None,
        "h2_zh_colloq_over_zh_v2_20m": significant_gain(tests_1b["guard_zh_colloq_vs_zh_v2_20m"]) if passed_1b else None,
        "h2_ja_kana_over_200m_ce": significant_gain(tests_1b["guard_ja_kana_vs_200m_ce"]) if passed_1b else None,
        "h2_ja_kana_over_ja_v6_200m": significant_gain(tests_1b["h2_ja_kana_over_ja_v6_200m"]) if passed_1b else None,
    }

    ext_kd = evaluate_200m_gates(
        tests_200m_kd["zh_public_vs_rs"],
        tests_200m_kd["zh_colloq_vs_rs"],
        tests_200m_kd["zh_standard_vs_v1"],
        tests_200m_kd["ja_kana_vs_v42"],
        tests_200m_kd["ja_kana_vs_c40"],
        tests_200m_kd["ja_colloq_vs_c40"],
        tests_200m_kd["en_vs_zero"],
        en_summary_kd,
    )
    kd_guards = {
        "kd_zh_public_not_below_ce": not significant_loss(kd_vs_ce["zh_public"]),
        "kd_zh_colloq_not_below_ce": not significant_loss(kd_vs_ce["zh_colloq"]),
        "kd_ja_kana_not_below_ce": not significant_loss(kd_vs_ce["ja_kana"]),
        "kd_ja_colloq_not_below_ce": not significant_loss(kd_vs_ce["ja_colloq"]),
        "kd_en_ksr_not_below_ce": not significant_loss(kd_vs_ce["en_ksr"]),
    }
    ext_ce = evaluate_200m_gates(
        tests_200m_ce["zh_public_vs_rs"],
        tests_200m_ce["zh_colloq_vs_rs"],
        tests_200m_ce["zh_standard_vs_v1"],
        tests_200m_ce["ja_kana_vs_v42"],
        tests_200m_ce["ja_kana_vs_c40"],
        tests_200m_ce["ja_colloq_vs_c40"],
        tests_200m_ce["en_vs_zero"],
        en_summary_ce,
    )

    kd_ok = all(ext_kd.values()) and all(kd_guards.values())
    ce_ok = all(ext_ce.values())
    if kd_ok:
        ships_200m = "multi-200m-32k-kd"
    elif ce_ok:
        ships_200m = "multi-200m-32k"
    else:
        ships_200m = None
    passed_200m = ships_200m is not None
    claims_200m = {
        "h2_kd_zh_public_gain": significant_gain(kd_vs_ce["zh_public"]) if kd_ok else None,
    }
    return {
        "1b": {**p_1b, **claims_1b, "passed": passed_1b, "ships": "multi-1b-32k" if passed_1b else None},
        "200m_kd": {**ext_kd, **kd_guards, **claims_200m, "passed": kd_ok},
        "200m_ce": {**ext_ce, "passed": ce_ok},
        "passed_1b": passed_1b,
        "ships_1b": "multi-1b-32k" if passed_1b else None,
        "passed_200m": passed_200m,
        "ships_200m": ships_200m,
    }


def _git(root, *args):
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)


def all_sha256():
    from vimeml.benchmarks import ja_gen_confirm as jc

    out = dict(BASE_SHA256)
    for path, expected in jc.SHA256.items():
        if path.startswith("artifacts/benchmarks/"):
            out[path] = expected
    return out


def check_committed(root):
    root = Path(root)
    for path in COMMITTED:
        if _git(root, "ls-files", "--error-unmatch", path).returncode:
            raise SystemExit(f"not committed: {path}")
        if _git(root, "diff", "--quiet", "HEAD", "--", path).returncode:
            raise SystemExit(f"differs from the committed version: {path}")
    text = (root / PLAN).read_text(encoding="utf-8")
    for token in (*BENCHMARKS_IN_PLAN, *(m["sha256"] for m in MODELS.values())):
        if token not in text:
            raise SystemExit(f"{PLAN} does not name {token}")
    return {
        "path": PLAN,
        "commit": _git(root, "log", "-1", "--format=%H", "--", PLAN).stdout.strip(),
        "head": _git(root, "rev-parse", "HEAD").stdout.strip(),
    }


def check_identities(root):
    root = Path(root)
    for path, expected in all_sha256().items():
        full = root / path
        if not full.exists() or file_sha(full) != expected:
            raise SystemExit(f"missing or SHA256 differs from the plan: {path}")


def _as_json(value):
    return json.loads(json.dumps(value))


def load_all_baselines(root):
    """Verify and load frozen ZH and JA baseline test rows without rerunning baseline models."""
    from vimeml.benchmarks import ja_gen_confirm as jc
    from vimeml.benchmarks import ja_v6_200m_confirm as j200
    from vimeml.benchmarks import kana_gen_ja as kg
    from vimeml.benchmarks import pinyin_gen_zh as pg
    from vimeml.benchmarks import zh_newword_reuse_confirm as znr

    root = Path(root)
    # 1. ZH r2 test baselines from zh-newword-reuse-confirmation run-01
    zh_ledger = json.loads((root / ZH_NR_BASE / "consumption.json").read_text(encoding="utf-8"))
    zh_finished = [a for a in zh_ledger["attempts"] if a["status"] == "finished"]
    if [a["directory"] for a in zh_finished] != ["run-01"] or not zh_finished[0]["passed"]:
        raise SystemExit("zh-newword-reuse-confirmation is not a single passing run-01")
    zh_run = root / ZH_NR_BASE / "run-01"
    zh_sum_sha = file_sha(zh_run / "summary.json")
    if zh_sum_sha != zh_finished[0]["summary_sha256"]:
        raise SystemExit("zh-newword-reuse-confirmation summary.json differs from consumption.json")
    zh_sum = json.loads((zh_run / "summary.json").read_text(encoding="utf-8"))
    zh_rows = {
        "rs_public": pg.read_jsonl(zh_run / "rs-p05-public-r2-test/rows.jsonl"),
        "rs_colloq": pg.read_jsonl(zh_run / "rs-p05-colloq-r2-test/rows.jsonl"),
        "c40_public": pg.read_jsonl(zh_run / "c40-public-r2-test/rows.jsonl"),
        "c40_colloq": pg.read_jsonl(zh_run / "c40-colloq-r2-test/rows.jsonl"),
    }
    if (
        _as_json(znr._pinyin_table(zh_rows["rs_public"], LAMBDA)) != zh_sum["table"]["public_r2"]["rs-p05"]
        or _as_json(znr._pinyin_table(zh_rows["c40_public"], LAMBDA)) != zh_sum["table"]["public_r2"]["c40"]
        or _as_json(znr._pinyin_table(zh_rows["rs_colloq"], LAMBDA)) != zh_sum["table"]["colloq_r2"]["rs-p05"]
        or _as_json(znr._pinyin_table(zh_rows["c40_colloq"], LAMBDA)) != zh_sum["table"]["colloq_r2"]["c40"]
    ):
        raise SystemExit("zh-newword-reuse-confirmation test rows do not reproduce its summary tables")

    # 2. JA v42 and c40 test baselines from ja-gen-confirmation run-01 (via ja_v6_200m_confirm)
    ja_rows, ja20m_rec = j200.load_baselines(root)

    # 3. JA 200M test baselines from ja-v6-200m-confirmation run-01
    j200_ledger = json.loads((root / JA_200M_BASE / "consumption.json").read_text(encoding="utf-8"))
    j200_finished = [a for a in j200_ledger["attempts"] if a["status"] == "finished"]
    if [a["directory"] for a in j200_finished] != ["run-01"] or j200_finished[0]["desktop"] != "vimeml-ja-v6-200m":
        raise SystemExit("ja-v6-200m-confirmation is not a single finished run-01 shipping vimeml-ja-v6-200m")
    j200_run = root / JA_200M_BASE / "run-01"
    j200_sum_sha = file_sha(j200_run / "summary.json")
    if j200_sum_sha != j200_finished[0]["summary_sha256"]:
        raise SystemExit("ja-v6-200m-confirmation summary.json differs from consumption.json")
    j200_sum = json.loads((j200_run / "summary.json").read_text(encoding="utf-8"))
    ja_rows["j200m-kana"] = kg.read_jsonl(j200_run / "200m-kana-test/kana-test-rows.jsonl")
    ja_rows["j200m-colloq"] = kg.read_jsonl(j200_run / "200m-colloq-test/kana-test-rows.jsonl")
    if (
        _as_json(jc.table(ja_rows["j200m-kana"], jc.gen_order, True)) != j200_sum["table"]["kana"]["200m"]
        or _as_json(jc.table(ja_rows["j200m-colloq"], jc.gen_order, True)) != j200_sum["table"]["colloq"]["200m"]
    ):
        raise SystemExit("ja-v6-200m-confirmation test rows do not reproduce its summary tables")

    record = {
        "zh_newword_reuse": {"directory": f"{ZH_NR_BASE}/run-01", "summary_sha256": zh_sum_sha},
        "ja_20m": ja20m_rec,
        "ja_200m": {"directory": f"{JA_200M_BASE}/run-01", "summary_sha256": j200_sum_sha},
    }
    return zh_rows, ja_rows, record


def _run_zh_standard_worker(root, spec):
    from vimeml.benchmarks import zh13_lm_scores as std_run
    from vimeml.deployment.multi_v1 import configure_fp32

    model_key = spec["model"]
    split = spec["split"]
    track = spec["track"]
    plan = spec.get("plan")
    score_dir = root / spec["out"]
    if (score_dir / "summary.json").exists():
        return

    cmd = [
        sys.executable, "-X", "utf8",
        str(root / "scripts/zh/benchmarks/score_standard_ime_zh.py"),
        "score",
        str(root / STD_FROZEN),
        str(score_dir),
        "--track", track,
        "--split", split,
        "--name", spec.get("name") or model_key,
    ]
    if model_key != "rime":
        scores_path = score_dir.parent / f"{score_dir.name}-scores.jsonl"
        if not scores_path.exists():
            configure_fp32(spec["device"])
            if model_key == "zh-v1":
                ckpt, tok = root / ZH_V1_MODEL, root / ZH_V1_TOKENIZER
            else:
                ckpt, tok = root / MODELS[model_key]["checkpoint"], root / TOKENIZER
            std_run.run(
                ckpt,
                tok,
                root / STD_FROZEN,
                scores_path,
                track=track,
                device=spec["device"],
                split=split,
                blind_plan=plan,
            )
        cmd.extend(["--scores", str(scores_path)])
    if split == "blind":
        cmd.extend(["--blind-plan", str(root / PLAN)])
    done = subprocess.run(cmd, check=False)
    if done.returncode:
        raise RuntimeError(f"score_standard_ime_zh failed ({done.returncode}) for {spec['out']}")


def _run_zh_pinyin_worker(root, spec):
    from vimeml.benchmarks import pinyin_gen_zh as pg
    from vimeml.deployment import zh_search as zs
    from vimeml.deployment.multi_v1 import configure_fp32, lm_scores_safe, load_multi, multi_zh_search
    from vimeml.deployment.zh_torch_backend import ModelBatchBackend
    from vimeml.posttraining.zh_readings import ReadingTable

    out_dir = root / spec["out"]
    if (out_dir / "summary.json").exists():
        return
    ckpt = root / MODELS[spec["model"]]["checkpoint"]
    frozen = root / spec["frozen"]
    contexts_path = Path(spec["contexts"]) if spec.get("contexts") else None
    split = spec["split"]
    si, sn = spec["shard"]

    configure_fp32(spec["device"])
    model, sp, meta = load_multi(ckpt, root / TOKENIZER, device=spec["device"])
    records, contexts = pg.load_set(frozen, limit=0, split=split, contexts=contexts_path, confirmation=spec.get("plan"))
    records = records[si::sn]

    backend = ModelBatchBackend(model, spec["device"])
    index = zs.Index(sp, ReadingTable(str(root / ZH_READINGS)))
    limit = int(model.config.context_length)
    rows = []
    started = time.time()
    prior_failures = 0

    for record in records:
        ctx = contexts.get(record["id"], "")
        for kind, keys in pg.inputs(record):
            ranked, stats_obj = multi_zh_search(backend, sp, index, keys, ctx, beam=BEAM, topk=TOPK, limit=limit)
            texts = [t for t, _, _ in ranked]
            priors = None
            if texts:
                sc = lm_scores_safe(model, sp, ctx, texts, device=spec["device"])
                if all(v is not None for v in sc):
                    priors = sc
                else:
                    prior_failures += 1
            rows.append({
                "id": record["id"],
                "kind": kind,
                "input": keys,
                "text": record["text"],
                "gen": texts,
                "genScores": [s for _, s, _ in ranked],
                "prior": priors,
                "calls": stats_obj.calls,
                "rows": stats_obj.rows,
            })

    out_dir.mkdir(parents=True, exist_ok=True)
    pg.write_jsonl(out_dir / "rows.jsonl", rows)
    write_json(
        out_dir / "summary.json",
        {
            "model": spec["model"],
            "split": split,
            "checkpoint_sha256": meta["checkpoint_sha256"],
            "shard": [si, sn],
            "inputs": len(rows),
            "prior_failures": prior_failures,
            "seconds": round(time.time() - started, 1),
        },
    )


def _run_ja_kana_worker(root, spec):
    from vimeml.benchmarks import ja_gen_confirm as jc
    from vimeml.benchmarks import kana_gen_ja as kg
    from vimeml.deployment.ja_search import KanaIndex
    from vimeml.deployment.multi_v1 import (
        configure_fp32,
        disallowed_output_ids,
        ja_task_scores,
        lm_scores_safe,
        load_multi,
        multi_ja_search,
    )
    from vimeml.deployment.zh_torch_backend import ModelBatchBackend

    out_dir = root / spec["out"]
    if (out_dir / "summary.json").exists():
        return
    ckpt = root / MODELS[spec["model"]]["checkpoint"]
    pool_dir = root / jc.POOLS[spec["pool"]]
    split = spec["split"]
    configure_fp32(spec["device"])
    model, sp, meta = load_multi(ckpt, root / TOKENIZER, device=spec["device"])
    _, pool_rows = kg.load_pool(pool_dir, confirmation=spec.get("plan"))

    backend = ModelBatchBackend(model, spec["device"])
    index = KanaIndex.load(root / KANA_INDEX)
    disallowed = disallowed_output_ids(sp)
    limit = int(model.config.context_length)
    started = time.time()
    out_rows = []
    fallbacks = 0
    prior_failures = 0

    for row in pool_rows:
        az_texts = [c["text"] for c in row["candidates"]]
        context = row.get("left_context") or ""
        reading = kg.row_reading(row)
        ranked, stats_obj = multi_ja_search(
            backend,
            sp,
            index,
            reading,
            context,
            beam=BEAM,
            topk=TOPK,
            limit=limit,
            fallback_free=True,
            disallowed=disallowed,
        )
        fallbacks += int(stats_obj.fallback)
        gen_texts = [t for t, _, _ in ranked]
        gen_beam_scores = [s for _, s, _ in ranked]
        union = list(dict.fromkeys(az_texts + gen_texts))
        u_gen = ja_task_scores(model, sp, reading, context, union, device=spec["device"])
        u_lm = lm_scores_safe(model, sp, context, union, device=spec["device"])
        prior_failures += sum(1 for v in u_lm if v is None)
        shown = kg.merge_and_rank(az_texts, gen_texts, u_gen, u_lm, lam=LAMBDA)
        lm_map = dict(zip(union, u_lm))
        lm_only_shown = kg.rank_lm_only(az_texts, [lm_map.get(t) for t in az_texts])
        out_rows.append({
            "id": row["id"],
            "source": row.get("source"),
            "group": row.get("group"),
            "provenance": row.get("provenance"),
            "left_context": context,
            "reading": reading,
            "answers": row["answers"],
            "d5_item": kg.is_d5_item(row),
            "azookey": az_texts,
            "gen": gen_texts,
            "gen_beam_scores": gen_beam_scores,
            "union": union,
            "union_gen_scores": u_gen,
            "union_lm_scores": u_lm,
            "shown": shown,
            "lm_only_shown": lm_only_shown,
            "search_calls": stats_obj.calls,
            "search_rows": stats_obj.rows,
            "search_mode": stats_obj.mode,
            "search_fallback": stats_obj.fallback,
        })

    out_dir.mkdir(parents=True, exist_ok=True)
    kg.write_jsonl(out_dir / f"kana-{split}-rows.jsonl", out_rows)
    write_json(
        out_dir / "summary.json",
        {
            "model": spec["model"],
            "pool": spec["pool"],
            "split": split,
            "checkpoint_sha256": meta["checkpoint_sha256"],
            "items": len(out_rows),
            "fallbacks": fallbacks,
            "prior_failures": prior_failures,
            "table": jc.table(out_rows, jc.gen_order, True),
            "seconds": round(time.time() - started, 1),
        },
    )


def _run_en_eval_worker(root, spec):
    from vimeml.deployment.multi_v1 import configure_fp32, evaluate_ime_en, load_multi

    out_dir = root / spec["out"]
    if (out_dir / "summary.json").exists():
        return
    ckpt = root / MODELS[spec["model"]]["checkpoint"]
    split = spec["split"]
    configure_fp32(spec["device"])
    model, sp, meta = load_multi(ckpt, root / TOKENIZER, device=spec["device"])
    started = time.time()
    res = evaluate_ime_en(
        model,
        sp,
        root / EN_BENCH,
        device=spec["device"],
        split=split,
        beam=BEAM,
        confirmation=spec.get("plan"),
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "per_item.json", res["per_item"])
    write_json(
        out_dir / "summary.json",
        {
            "model": spec["model"],
            "split": split,
            "checkpoint_sha256": meta["checkpoint_sha256"],
            "beam": BEAM,
            "metrics": res["metrics"],
            "seconds": round(time.time() - started, 1),
        },
    )


def run_worker(root, spec):
    """Execute one serial evaluation task assigned to a GPU worker."""
    root = Path(root)
    task = spec["task"]
    if task == "zh_standard":
        _run_zh_standard_worker(root, spec)
    elif task == "zh_pinyin":
        _run_zh_pinyin_worker(root, spec)
    elif task == "ja_kana":
        _run_ja_kana_worker(root, spec)
    elif task == "en_eval":
        _run_en_eval_worker(root, spec)
    else:
        raise ValueError(f"Unknown worker task: {task}")


def _run_tasks(root, tasks, device_spec="cuda"):
    pending = [t for t in tasks if not (root / t["out"] / "summary.json").exists()]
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

    def _dispatch(spec):
        dev = dev_queue.get()
        try:
            payload = json.dumps({**spec, "device": dev}, ensure_ascii=False)
            done = subprocess.run(
                [sys.executable, "-X", "utf8", str(root / SCRIPT), "--worker", payload],
                check=False,
            )
            if done.returncode:
                raise RuntimeError(f"worker failed ({done.returncode}) for {spec['out']} on {dev}")
        finally:
            dev_queue.put(dev)

    with ThreadPoolExecutor(max_workers=min(len(devices), len(pending))) as pool:
        futures = [pool.submit(_dispatch, spec) for spec in pending]
        for fut in futures:
            fut.result()


def _merge_zh_pinyin_shards(root, shard_dirs, frozen_rel, out_dir, contexts=None, confirmation=None):
    from vimeml.benchmarks import pinyin_gen_zh as pg
    from vimeml.benchmarks import zh_newword_reuse_confirm as znr

    records, _ = pg.load_set(root / frozen_rel, limit=0, split="test", contexts=contexts, confirmation=confirmation)
    order = {r["id"]: i for i, r in enumerate(records)}
    rows = [row for d in shard_dirs for row in pg.read_jsonl(d / "rows.jsonl")]
    rows.sort(key=lambda r: order[r["id"]])
    expected = sum(len(pg.inputs(r)) for r in records)
    if len(rows) != expected:
        raise SystemExit(f"Merged zh_pinyin rows {len(rows)} != expected {expected} in {out_dir}")
    metas = [json.loads((d / "summary.json").read_text(encoding="utf-8")) for d in shard_dirs]
    out_dir.mkdir(parents=True, exist_ok=True)
    pg.write_jsonl(out_dir / "rows.jsonl", rows)
    summary = {
        "model": metas[0]["model"],
        "split": "test",
        "checkpoint_sha256": metas[0]["checkpoint_sha256"],
        "inputs": len(rows),
        "prior_failures": sum(int(m["prior_failures"]) for m in metas),
        "table": znr._pinyin_table(rows, LAMBDA),
        "seconds": round(max(float(m["seconds"]) for m in metas), 1),
    }
    write_json(out_dir / "summary.json", summary)
    return rows, summary


def preflight(root, out, device_spec="cuda"):
    """Verify 1b and 200m-kd reproduce judged development numbers within strict tolerances."""
    from vimeml.benchmarks import ja_gen_confirm as jc
    from vimeml.benchmarks import kana_gen_ja as kg

    rel_out = out.relative_to(root).as_posix()
    tasks = []
    for m in ("1b", "200m-kd"):
        tasks.extend([
            {"task": "zh_standard", "model": m, "track": "full", "split": "development",
             "out": f"{rel_out}/preflight-{m}-zh-standard-dev", "plan": None},
            {"task": "ja_kana", "model": m, "pool": "kana-development", "split": "development",
             "out": f"{rel_out}/preflight-{m}-ja-kana-dev", "plan": None},
            {"task": "en_eval", "model": m, "split": "development",
             "out": f"{rel_out}/preflight-{m}-en-dev", "plan": None},
        ])
    _run_tasks(root, tasks, device_spec)

    report = {"passed": True}
    for m in ("1b", "200m-kd"):
        judged = JUDGED_DEV[m]
        std_sum = json.loads((out / f"preflight-{m}-zh-standard-dev/summary.json").read_text("utf-8"))
        std_top1 = int(std_sum["all"]["top1"])
        std_fb = int(std_sum["fallbacks"])
        std_ok = std_fb == 0 and abs(std_top1 - judged["zh_standard_full_top1"]) <= PREFLIGHT_STD_TOL

        ja_rows = kg.read_jsonl(out / f"preflight-{m}-ja-kana-dev/kana-development-rows.jsonl")
        ja_lenient = sum(jc.top1(ja_rows, jc.gen_order, "notation_lenient").values())
        ja_exact = sum(jc.top1(ja_rows, jc.gen_order, "exact").values())
        ja_fb = sum(bool(r.get("search_fallback")) for r in ja_rows)
        ja_ok = (
            len(ja_rows) == 600
            and ja_fb == 0
            and abs(ja_lenient - judged["ja_kana_lenient"]) <= PREFLIGHT_JA_TOL
            and abs(ja_exact - judged["ja_kana_exact"]) <= PREFLIGHT_JA_TOL
        )

        en_sum = json.loads((out / f"preflight-{m}-en-dev/summary.json").read_text("utf-8"))
        en_ksr = float(en_sum["metrics"]["overall"]["ksr"])
        en_ok = int(en_sum["metrics"]["overall"]["cases"]) == 400 and abs(en_ksr - judged["en_ksr"]) <= PREFLIGHT_EN_TOL

        arm_passed = std_ok and ja_ok and en_ok
        report[m] = {
            "zh_standard_full": {
                "items": int(std_sum["all"]["n"]),
                "judged_top1": judged["zh_standard_full_top1"],
                "top1": std_top1,
                "fallbacks": std_fb,
                "ok": std_ok,
            },
            "ja_kana_development": {
                "items": len(ja_rows),
                "judged_lenient": judged["ja_kana_lenient"],
                "lenient": ja_lenient,
                "judged_exact": judged["ja_kana_exact"],
                "exact": ja_exact,
                "fallbacks": ja_fb,
                "ok": ja_ok,
            },
            "en_development": {
                "cases": int(en_sum["metrics"]["overall"]["cases"]),
                "judged_ksr": judged["en_ksr"],
                "ksr": en_ksr,
                "ok": en_ok,
            },
            "passed": arm_passed,
        }
        report["passed"] &= arm_passed
    return report


def _norm_pinyin_paired(base, new):
    from vimeml.benchmarks import zh_newword_reuse_confirm as znr

    res = znr._pinyin_paired(base, new, LAMBDA)
    return {
        **res,
        "net": int(res["gained"]) - int(res["lost"]),
        "gain": res["gained"],
        "loss": res["lost"],
        "cluster_sign_flip_p": res["p"],
    }


def _norm_std_compare(root, dir_a, dir_b, comp_out):
    done = subprocess.run(
        [
            sys.executable, "-X", "utf8",
            str(root / "scripts/zh/benchmarks/score_standard_ime_zh.py"),
            "compare", str(dir_a), str(dir_b), str(comp_out),
        ],
        check=False,
    )
    if done.returncode:
        raise RuntimeError(f"score_standard_ime_zh compare failed: {dir_a} vs {dir_b}")
    comp = json.loads(comp_out.read_text("utf-8"))
    t1 = comp["top1"]
    return {
        "top1": {**t1, "diff": t1["net"], "p": t1["cluster_sign_flip_p"]},
        "top3": comp["top3"],
        "top1_by_source": comp["top1_by_source"],
    }


def _en_paired(base_items, new_items):
    if [r["id"] for r in base_items] != [r["id"] for r in new_items]:
        raise SystemExit("English per_item IDs differ between baseline and candidate")
    labels = [r["host"] for r in base_items]
    saved_diff = [int(n["saved_chars"]) - int(b["saved_chars"]) for b, n in zip(base_items, new_items)]
    tot_chars = sum(int(r["target_len"]) for r in base_items)
    base_saved = sum(int(r["saved_chars"]) for r in base_items)
    new_saved = sum(int(r["saved_chars"]) for r in new_items)
    net_saved = new_saved - base_saved
    sf_p = stats.sign_flip_p(saved_diff, labels, draws=DRAWS, seed=0)
    ci_95 = stats.bootstrap_interval(saved_diff, labels, draws=10000, seed=0)
    b_ksr = round(100.0 * base_saved / max(1, tot_chars), 2)
    c_ksr = round(100.0 * new_saved / max(1, tot_chars), 2)
    return {
        "cases": len(base_items),
        "clusters": len(set(labels)),
        "total_chars": tot_chars,
        "baseline_saved_chars": base_saved,
        "candidate_saved_chars": new_saved,
        "baseline_ksr": b_ksr,
        "candidate_ksr": c_ksr,
        "ksr_diff_points": round(c_ksr - b_ksr, 2),
        "diff": net_saved,
        "net": net_saved,
        "gain": sum(1 for d in saved_diff if d > 0),
        "loss": sum(1 for d in saved_diff if d < 0),
        "p": sf_p,
        "cluster_sign_flip_p": sf_p,
        "cluster_bootstrap_95": ci_95,
        "next_top1": stats.paired([bool(r["next_top1"]) for r in base_items],
                                  [bool(r["next_top1"]) for r in new_items], labels),
        "p2_top1": stats.paired([bool(r["p2_top1"]) for r in base_items],
                                [bool(r["p2_top1"]) for r in new_items], labels),
    }


def _strip_std_summary(summary_dict):
    keep = (
        "version", "track", "split", "system", "fallbacks", "empty_pools",
        "boundary_retokenized_items", "all", "macro_sources", "by_source",
        "by_length", "sensitivity_without_overlap", "overlap_items",
    )
    return {k: summary_dict[k] for k in keep if k in summary_dict}


def run(root, device="cuda", preflight_only=False):
    """Execute the complete one-shot confirmation workflow after checking cleanliness and preflight."""
    from vimeml.benchmarks import ja_gen_confirm as jc
    from vimeml.benchmarks import kana_gen_ja as kg
    from vimeml.benchmarks import zh_newword_reuse_confirm as znr

    root = Path(root).resolve()
    check_identities(root)
    plan = check_committed(root)
    zh_base, ja_base, baseline_record = load_all_baselines(root)

    ledger = root / BASE / "consumption.json"
    record = json.loads(ledger.read_text("utf-8")) if ledger.exists() else {
        "benchmarks": [f"{b} test/blind" for b in BENCHMARKS_IN_PLAN],
        "models": ["vimeml-multi-v1-1b", "vimeml-multi-v1-200m"],
        "attempts": [],
    }
    if any(a["status"] == "finished" for a in record["attempts"]):
        raise SystemExit("the vimeml-multi-v1 confirmation already finished; it is not rerun")

    (root / BASE).mkdir(parents=True, exist_ok=True)
    last = record["attempts"][-1] if record["attempts"] else None
    resume_dir = (root / BASE / last["directory"]) if (last and last.get("status") == "opened") else None
    if (
        resume_dir is not None
        and resume_dir.is_dir()
        and not (resume_dir / "summary.json").exists()
        and not preflight_only
    ):
        attempt = last
        out = resume_dir
        rel_out = out.relative_to(root).as_posix()
        pf_path = out / "preflight.json"
        if pf_path.is_file():
            saved_pf = json.loads(pf_path.read_text(encoding="utf-8"))
            if not saved_pf.get("passed"):
                raise SystemExit("existing preflight.json did not pass")
        else:
            check = preflight(root, out, device)
            write_json(pf_path, {**check, "baselines": baseline_record})
            if not check["passed"]:
                raise SystemExit(f"preflight failed ({json.dumps(check)}); test not opened")
        opened_head = attempt["plan"].get("opened_head") or attempt["plan"]["head"]
        attempt["plan"] = {**plan, "opened_head": opened_head}
        write_json(ledger, record)
    else:
        out = root / BASE / f"run-{len(list((root / BASE).glob('run-*'))) + 1:02d}"
        out.mkdir()
        rel_out = out.relative_to(root).as_posix()

        check = preflight(root, out, device)
        write_json(out / "preflight.json", {**check, "baselines": baseline_record})
        if not check["passed"]:
            raise SystemExit(f"preflight failed ({json.dumps(check)}); test not opened")
        if preflight_only:
            return {"preflight": check, "baselines": baseline_record, "directory": str(out)}

        attempt = {
            "directory": out.name,
            "plan": plan,
            "status": "opened",
            "opened_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        record["attempts"].append(attempt)
        write_json(ledger, record)

    sys.path.insert(0, str(root / "scripts/zh/benchmarks"))
    import contexts_pinyin_ime_zh as C  # noqa: E402

    pub_test_ctx = out / "public-r2-test-contexts.jsonl"
    pub_test_ctx.write_text(C.build(root / PUBLIC_R2_FROZEN, "test"), encoding="utf-8")
    if file_sha(pub_test_ctx) != BASE_SHA256[f"{ZH_NR_BASE}/run-01/public-r2-test-contexts.jsonl"]:
        raise SystemExit("built public-r2-test-contexts.jsonl differs from zh-newword-reuse-confirmation run-01")
    col_test_ctx = root / COLLOQ_R2_FROZEN / "test-contexts.jsonl"

    core_tasks = []
    # Run heavier 1b tasks first, then 200m-kd, 200m-ce, and small zh-v1/rime reference runs.
    for m in ("1b", "200m-kd", "200m-ce"):
        for s_idx in (0, 1):
            core_tasks.append({
                "task": "zh_pinyin", "model": m, "frozen": COLLOQ_R2_FROZEN,
                "out": f"{rel_out}/{m}-colloq-r2-test-s{s_idx}", "split": "test",
                "contexts": str(col_test_ctx), "shard": [s_idx, 2], "plan": plan,
            })
        for s_idx in (0, 1):
            core_tasks.append({
                "task": "zh_pinyin", "model": m, "frozen": PUBLIC_R2_FROZEN,
                "out": f"{rel_out}/{m}-public-r2-test-s{s_idx}", "split": "test",
                "contexts": str(pub_test_ctx), "shard": [s_idx, 2], "plan": plan,
            })
        core_tasks.extend([
            {"task": "ja_kana", "model": m, "pool": "kana-test", "split": "test",
             "out": f"{rel_out}/{m}-ja-kana-test", "plan": plan},
            {"task": "ja_kana", "model": m, "pool": "colloq-test", "split": "test",
             "out": f"{rel_out}/{m}-ja-colloq-test", "plan": plan},
            {"task": "en_eval", "model": m, "split": "test",
             "out": f"{rel_out}/{m}-en-test", "plan": plan},
            {"task": "zh_standard", "model": m, "track": "full", "split": "blind", "name": m,
             "out": f"{rel_out}/{m}-zh-standard-full-blind", "plan": plan},
            {"task": "zh_standard", "model": m, "track": "abbrev", "split": "blind", "name": m,
             "out": f"{rel_out}/{m}-zh-standard-abbrev-blind", "plan": plan},
        ])
    for ref_m in ("zh-v1", "rime"):
        for track in ("full", "abbrev"):
            core_tasks.append({
                "task": "zh_standard", "model": ref_m, "track": track, "split": "blind", "name": ref_m,
                "out": f"{rel_out}/{ref_m}-zh-standard-{track}-blind", "plan": plan,
            })

    _run_tasks(root, core_tasks, device)

    # Merge ZH pinyin test shards and collect all test/blind outputs
    zh_pub_rows, zh_pub_tables = {}, {}
    zh_col_rows, zh_col_tables = {}, {}
    zh_pinyin_prior_failures = {}
    for m in ("1b", "200m-kd", "200m-ce"):
        pub_r, pub_s = _merge_zh_pinyin_shards(
            root, [out / f"{m}-public-r2-test-s0", out / f"{m}-public-r2-test-s1"],
            PUBLIC_R2_FROZEN, out / f"{m}-public-r2-test",
            contexts=pub_test_ctx, confirmation=plan,
        )
        col_r, col_s = _merge_zh_pinyin_shards(
            root, [out / f"{m}-colloq-r2-test-s0", out / f"{m}-colloq-r2-test-s1"],
            COLLOQ_R2_FROZEN, out / f"{m}-colloq-r2-test",
            contexts=col_test_ctx, confirmation=plan,
        )
        zh_pub_rows[m], zh_pub_tables[m] = pub_r, pub_s["table"]
        zh_col_rows[m], zh_col_tables[m] = col_r, col_s["table"]
        zh_pinyin_prior_failures[f"{m}-public-r2"] = int(pub_s["prior_failures"])
        zh_pinyin_prior_failures[f"{m}-colloq-r2"] = int(col_s["prior_failures"])

    # Verify Standard reference counts & summarize
    std_tables = {"full": {}, "abbrev": {}}
    std_fallbacks = {}
    for m in ("rime", "zh-v1", "1b", "200m-kd", "200m-ce"):
        for track in ("full", "abbrev"):
            s = json.loads((out / f"{m}-zh-standard-{track}-blind/summary.json").read_text("utf-8"))
            std_tables[track][m] = _strip_std_summary(s)
            std_fallbacks[f"{m}-{track}"] = int(s["fallbacks"])
    if std_tables["full"]["rime"]["all"]["top1"] != 1045:
        raise SystemExit(f"Standard blind Rime baseline mismatch: {std_tables['full']['rime']['all']['top1']} != 1045")
    if std_tables["full"]["zh-v1"]["all"]["top1"] != 1355:
        raise SystemExit(f"Standard blind zh-v1 baseline mismatch: {std_tables['full']['zh-v1']['all']['top1']} != 1355")

    std_cmp = {}
    for label, a_m, b_m in (
        ("1b_vs_zh_v1_full", "zh-v1", "1b"),
        ("200m_kd_vs_zh_v1_full", "zh-v1", "200m-kd"),
        ("200m_ce_vs_zh_v1_full", "zh-v1", "200m-ce"),
        ("1b_vs_200m_ce_full", "200m-ce", "1b"),
        ("200m_kd_vs_200m_ce_full", "200m-ce", "200m-kd"),
        ("1b_vs_zh_v1_abbrev", "zh-v1", "1b"),
        ("200m_kd_vs_zh_v1_abbrev", "zh-v1", "200m-kd"),
        ("200m_ce_vs_zh_v1_abbrev", "zh-v1", "200m-ce"),
    ):
        tr = "abbrev" if label.endswith("_abbrev") else "full"
        std_cmp[label] = _norm_std_compare(
            root,
            out / f"{a_m}-zh-standard-{tr}-blind",
            out / f"{b_m}-zh-standard-{tr}-blind",
            out / f"compare-zh-std-{label}.json",
        )

    # JA kana & colloq
    ja_rows_arm = {"kana": {}, "colloq": {}}
    ja_tables = {"kana": {
        "v42": jc.table(ja_base["v42-kana"], jc.v42_order),
        "c40": jc.table(ja_base["c40-kana"], jc.gen_order, True),
        "ja-v6-200m": jc.table(ja_base["j200m-kana"], jc.gen_order, True),
    }, "colloq": {
        "v42": jc.table(ja_base["v42-colloq"], jc.v42_order),
        "c40": jc.table(ja_base["c40-colloq"], jc.gen_order, True),
        "ja-v6-200m": jc.table(ja_base["j200m-colloq"], jc.gen_order, True),
    }}
    ja_fallbacks = {}
    ja_prior_failures = {}
    for m in ("1b", "200m-kd", "200m-ce"):
        for s in ("kana", "colloq"):
            d = out / f"{m}-ja-{s}-test"
            meta_j = json.loads((d / "summary.json").read_text("utf-8"))
            rows_j = kg.read_jsonl(d / "kana-test-rows.jsonl")
            ja_rows_arm[s][m] = rows_j
            ja_tables[s][m] = jc.table(rows_j, jc.gen_order, True)
            ja_fallbacks[f"{m}-{s}"] = int(meta_j["fallbacks"])
            ja_prior_failures[f"{m}-{s}"] = int(meta_j["prior_failures"])

    # EN
    en_items, en_summaries = {}, {}
    for m in ("1b", "200m-kd", "200m-ce"):
        d = out / f"{m}-en-test"
        en_items[m] = json.loads((d / "per_item.json").read_text("utf-8"))
        en_summaries[m] = json.loads((d / "summary.json").read_text("utf-8"))["metrics"]
    en_zero_items = [{**r, "saved_chars": 0, "next_top1": False, "p2_top1": False} for r in en_items["1b"]]

    # Paired comparisons required by the preregistered decision tree
    lenient = "notation_lenient"
    tests_1b = {
        "h1_zh_pinyin": _norm_pinyin_paired(zh_pub_rows["200m-ce"], zh_pub_rows["1b"]),
        "h1_ja_kana_vs_v42": jc.paired(ja_base["v42-kana"], jc.v42_order, ja_rows_arm["kana"]["1b"], jc.gen_order, lenient, False),
        "h1_en_ksr": _en_paired(en_items["200m-ce"], en_items["1b"]),
        "guard_zh_public_vs_zh_v2_20m": _norm_pinyin_paired(zh_base["rs_public"], zh_pub_rows["1b"]),
        "guard_zh_colloq_vs_zh_v2_20m": _norm_pinyin_paired(zh_base["rs_colloq"], zh_col_rows["1b"]),
        "guard_zh_standard_vs_zh_v1": std_cmp["1b_vs_zh_v1_full"]["top1"],
        "guard_ja_kana_vs_ja_v6_20m": jc.paired(ja_base["c40-kana"], jc.gen_order, ja_rows_arm["kana"]["1b"], jc.gen_order, lenient, False),
        "guard_ja_colloq_vs_ja_v6_20m": jc.paired(ja_base["c40-colloq"], jc.gen_order, ja_rows_arm["colloq"]["1b"], jc.gen_order, lenient, True),
        "guard_ja_kana_vs_200m_ce": jc.paired(ja_rows_arm["kana"]["200m-ce"], jc.gen_order, ja_rows_arm["kana"]["1b"], jc.gen_order, lenient, False),
        "guard_ja_colloq_vs_200m_ce": jc.paired(ja_rows_arm["colloq"]["200m-ce"], jc.gen_order, ja_rows_arm["colloq"]["1b"], jc.gen_order, lenient, True),
        "h2_ja_kana_over_ja_v6_200m": jc.paired(ja_base["j200m-kana"], jc.gen_order, ja_rows_arm["kana"]["1b"], jc.gen_order, lenient, False),
    }

    tests_200m = {}
    for m, cmp_key in (("200m-kd", "200m_kd_vs_zh_v1_full"), ("200m-ce", "200m_ce_vs_zh_v1_full")):
        tests_200m[m] = {
            "zh_public_vs_rs": _norm_pinyin_paired(zh_base["rs_public"], zh_pub_rows[m]),
            "zh_colloq_vs_rs": _norm_pinyin_paired(zh_base["rs_colloq"], zh_col_rows[m]),
            "zh_standard_vs_v1": std_cmp[cmp_key]["top1"],
            "ja_kana_vs_v42": jc.paired(ja_base["v42-kana"], jc.v42_order, ja_rows_arm["kana"][m], jc.gen_order, lenient, False),
            "ja_kana_vs_c40": jc.paired(ja_base["c40-kana"], jc.gen_order, ja_rows_arm["kana"][m], jc.gen_order, lenient, False),
            "ja_colloq_vs_c40": jc.paired(ja_base["c40-colloq"], jc.gen_order, ja_rows_arm["colloq"][m], jc.gen_order, lenient, True),
            "en_vs_zero": _en_paired(en_zero_items, en_items[m]),
        }

    kd_vs_ce = {
        "zh_public": _norm_pinyin_paired(zh_pub_rows["200m-ce"], zh_pub_rows["200m-kd"]),
        "zh_colloq": _norm_pinyin_paired(zh_col_rows["200m-ce"], zh_col_rows["200m-kd"]),
        "ja_kana": jc.paired(ja_rows_arm["kana"]["200m-ce"], jc.gen_order, ja_rows_arm["kana"]["200m-kd"], jc.gen_order, lenient, False),
        "ja_colloq": jc.paired(ja_rows_arm["colloq"]["200m-ce"], jc.gen_order, ja_rows_arm["colloq"]["200m-kd"], jc.gen_order, lenient, True),
        "en_ksr": _en_paired(en_items["200m-ce"], en_items["200m-kd"]),
    }

    descriptive = {
        "1b_zh_standard_vs_v1_abbrev": std_cmp["1b_vs_zh_v1_abbrev"],
        "1b_zh_colloq_vs_200m_ce": _norm_pinyin_paired(zh_col_rows["200m-ce"], zh_col_rows["1b"]),
        "1b_ja_colloq_vs_ja_v6_200m": jc.paired(ja_base["j200m-colloq"], jc.gen_order, ja_rows_arm["colloq"]["1b"], jc.gen_order, lenient, True),
        "1b_ja_kana_vs_200m_kd": jc.paired(ja_rows_arm["kana"]["200m-kd"], jc.gen_order, ja_rows_arm["kana"]["1b"], jc.gen_order, lenient, False),
        "1b_ja_colloq_vs_200m_kd": jc.paired(ja_rows_arm["colloq"]["200m-kd"], jc.gen_order, ja_rows_arm["colloq"]["1b"], jc.gen_order, lenient, True),
        "1b_en_ksr_vs_200m_kd": _en_paired(en_items["200m-kd"], en_items["1b"]),
        "1b_en_ksr_vs_zero": _en_paired(en_zero_items, en_items["1b"]),
        "1b_zh_standard_vs_200m_ce_full": std_cmp["1b_vs_200m_ce_full"]["top1"],
        "200m_kd_zh_standard_vs_200m_ce_full": std_cmp["200m_kd_vs_200m_ce_full"]["top1"],
        "200m_kd_zh_standard_vs_v1_abbrev": std_cmp["200m_kd_vs_zh_v1_abbrev"]["top1"],
        "200m_ce_zh_standard_vs_v1_abbrev": std_cmp["200m_ce_vs_zh_v1_abbrev"]["top1"],
    }

    decision = decide(tests_1b, tests_200m["200m-kd"], tests_200m["200m-ce"], kd_vs_ce, en_summaries["200m-kd"], en_summaries["200m-ce"])
    result = {
        "candidates": MODELS,
        "tokenizer_sha256": TOKENIZER_SHA256,
        "kana_index_sha256": KANA_INDEX_SHA256,
        "zh_readings_sha256": ZH_READINGS_SHA256,
        "plan": plan,
        "baselines": baseline_record,
        "settings": {"beam": BEAM, "topk": TOPK, "lambda": LAMBDA, "alpha": ALPHA, "draws": DRAWS},
        "decision": decision,
        "tests_1b": tests_1b,
        "tests_200m_kd": tests_200m["200m-kd"],
        "tests_200m_ce": tests_200m["200m-ce"],
        "kd_vs_ce": kd_vs_ce,
        "descriptive": descriptive,
        "search_fallbacks": {
            "zh_standard": std_fallbacks,
            "ja_kana": ja_fallbacks,
        },
        "prior_failures": {
            "zh_pinyin": zh_pinyin_prior_failures,
            "ja_kana": ja_prior_failures,
        },
        "table": {
            "zh_public_r2": {
                "c40": znr._pinyin_table(zh_base["c40_public"], LAMBDA),
                "zh-v2-20m": znr._pinyin_table(zh_base["rs_public"], LAMBDA),
                **zh_pub_tables,
            },
            "zh_colloq_r2": {
                "c40": znr._pinyin_table(zh_base["c40_colloq"], LAMBDA),
                "zh-v2-20m": znr._pinyin_table(zh_base["rs_colloq"], LAMBDA),
                **zh_col_tables,
            },
            "zh_standard_blind": std_tables,
            "ja_kana": ja_tables["kana"],
            "ja_colloq": ja_tables["colloq"],
            "ime_en_v1": en_summaries,
        },
    }
    write_json(out / "summary.json", result)
    attempt.update(
        status="finished",
        summary_sha256=file_sha(out / "summary.json"),
        passed_1b=decision["passed_1b"],
        ships_1b=decision["ships_1b"],
        passed_200m=decision["passed_200m"],
        ships_200m=decision["ships_200m"],
    )
    write_json(ledger, record)
    return result
