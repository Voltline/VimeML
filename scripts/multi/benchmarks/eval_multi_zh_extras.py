"""Development-only Chinese evaluation helper for vimeml-multi-v1 checkpoints.

Completes Chinese development benchmarks that were not part of the initial offline multi-v1
dev sweep (`ime-pinyin-zh-colloq-v1` r1/r2 dev, `ime-pinyin-zh-v1` r2 dev, and
`ime-predict-zh-v1` tracks A-D on development). Test and blind splits are strictly forbidden here.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from vimeml.benchmarks import pinyin_gen_zh as pg  # noqa: E402
from vimeml.deployment import zh_search as zs  # noqa: E402
from vimeml.deployment.multi_v1 import configure_fp32, lm_scores_safe, load_multi, multi_zh_search  # noqa: E402
from vimeml.deployment.zh_torch_backend import ModelBatchBackend  # noqa: E402
from vimeml.posttraining.zh_readings import ReadingTable  # noqa: E402
from vimeml.training.data import write_json  # noqa: E402

DEFAULT_READINGS = ROOT / "outputs/zh-readings/dict/vime_pinyin.dict.yaml"
DEFAULT_LAMBDAS = (0.0, 0.8, 1.2, 1.6, 2.0)


def _assert_development_frozen(frozen_dir):
    frozen = Path(frozen_dir)
    manifest_path = frozen / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"Missing frozen manifest: {manifest_path}")
    return frozen


def eval_zh_pinyin_dev(checkpoint, tokenizer, readings_path, frozen_dir, device, out_dir,
                       beam=16, topk=10, shard=(0, 1), lambdas=DEFAULT_LAMBDAS):
    """Run constrained zh pinyin generation + self-LM prior scoring on development only."""
    frozen = _assert_development_frozen(frozen_dir)
    si, sn = int(shard[0]), int(shard[1])
    if not 0 <= si < sn:
        raise ValueError(f"Invalid shard {shard}")

    configure_fp32(device)
    model, sp, meta = load_multi(checkpoint, tokenizer, device=device)
    records, contexts = pg.load_set(frozen, limit=0, split="development")
    records = records[si::sn]

    backend = ModelBatchBackend(model, device)
    index = zs.Index(sp, ReadingTable(str(readings_path)))
    limit = int(model.config.context_length)
    rows = []
    started = time.time()
    prior_failures = 0

    for pos, record in enumerate(records, 1):
        ctx = contexts.get(record["id"], "")
        for kind, keys in pg.inputs(record):
            ranked, stats = multi_zh_search(backend, sp, index, keys, ctx, beam=beam, topk=topk, limit=limit)
            texts = [t for t, _, _ in ranked]
            priors = None
            if texts:
                sc = lm_scores_safe(model, sp, ctx, texts, device=device)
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
                "calls": stats.calls,
                "rows": stats.rows,
            })
        if pos % 100 == 0 or pos == len(records):
            print(f"[zh-pinyin-dev shard {si}/{sn}] {pos}/{len(records)} {time.time() - started:.1f}s", flush=True)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pg.write_jsonl(out / "rows.jsonl", rows)
    lambda_tables = {f"{lv:.2f}": pg.table(rows, lv) for lv in lambdas}
    summary = {
        "split": "development",
        "frozen_dir": str(frozen),
        "checkpoint": str(meta["checkpoint"]),
        "checkpoint_sha256": meta["checkpoint_sha256"],
        "step": meta["step"],
        "beam": beam,
        "topk": topk,
        "shard": [si, sn],
        "inputs": len(rows),
        "prior_failures": prior_failures,
        "tables_by_lambda": lambda_tables,
        "seconds": round(time.time() - started, 1),
    }
    write_json(out / "summary.json", summary)
    return summary


def merge_zh_pinyin_dev(shard_dirs, frozen_dir, out_dir, lambdas=DEFAULT_LAMBDAS):
    """Merge sharded zh-pinyin-dev runs in canonical development record order."""
    frozen = _assert_development_frozen(frozen_dir)
    dirs = [Path(d) for d in shard_dirs]
    metas = [json.loads((d / "summary.json").read_text(encoding="utf-8")) for d in dirs]
    total = int(metas[0]["shard"][1])
    if len(dirs) != total:
        raise ValueError(f"Expected {total} shards, got {len(dirs)}")
    if sorted(m["shard"][0] for m in metas) != list(range(total)):
        raise ValueError("Incomplete pinyin shards")
    if len({m["checkpoint_sha256"] for m in metas}) != 1:
        raise ValueError("Shards come from different checkpoints")
    if any(m.get("split") != "development" for m in metas):
        raise ValueError("Only development shards may be merged here")

    records, _ = pg.load_set(frozen, limit=0, split="development")
    order = {r["id"]: i for i, r in enumerate(records)}
    rows = [row for d in dirs for row in pg.read_jsonl(d / "rows.jsonl")]
    rows.sort(key=lambda r: order[r["id"]])
    expected_n = sum(len(pg.inputs(r)) for r in records)
    if len(rows) != expected_n:
        raise ValueError(f"Merged pinyin rows {len(rows)} != expected {expected_n}")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pg.write_jsonl(out / "rows.jsonl", rows)
    lambda_tables = {f"{lv:.2f}": pg.table(rows, lv) for lv in lambdas}
    summary = {
        "split": "development",
        "frozen_dir": str(frozen),
        "checkpoint": metas[0]["checkpoint"],
        "checkpoint_sha256": metas[0]["checkpoint_sha256"],
        "step": metas[0]["step"],
        "beam": metas[0]["beam"],
        "topk": metas[0]["topk"],
        "inputs": len(rows),
        "prior_failures": sum(int(m["prior_failures"]) for m in metas),
        "tables_by_lambda": lambda_tables,
        "seconds": round(max(float(m["seconds"]) for m in metas), 1),
        "merged_shards": total,
    }
    write_json(out / "summary.json", summary)
    return summary


def eval_zh_predict_dev(checkpoint, tokenizer, out_dir, device="cuda", tracks="all", limit=0):
    """Run and score `ime-predict-zh-v1` on development using `predict_ime_zh.py`."""
    script = ROOT / "scripts/zh/benchmarks/predict_ime_zh.py"
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cmd_run = [
        sys.executable, "-X", "utf8", str(script), "run",
        "--model", "vime",
        "--checkpoint", str(checkpoint),
        "--tokenizer", str(tokenizer),
        "--device", str(device),
        "--tracks", str(tracks),
        "--limit", str(limit),
        "--out", str(out),
    ]
    res_run = subprocess.run(cmd_run, check=False)
    if res_run.returncode:
        raise SystemExit(f"predict_ime_zh.py run failed with exit code {res_run.returncode}")
    cmd_score = [
        sys.executable, "-X", "utf8", str(script), "score",
        "--run", str(out),
    ]
    res_score = subprocess.run(cmd_score, check=False)
    if res_score.returncode:
        raise SystemExit(f"predict_ime_zh.py score failed with exit code {res_score.returncode}")
    return json.loads((out / "score.json").read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_py = sub.add_parser("zh-pinyin-dev")
    p_py.add_argument("--checkpoint", type=Path, required=True)
    p_py.add_argument("--tokenizer", type=Path, required=True)
    p_py.add_argument("--readings", type=Path, default=DEFAULT_READINGS)
    p_py.add_argument("--frozen", type=Path, required=True)
    p_py.add_argument("--out", type=Path, required=True)
    p_py.add_argument("--device", default="cuda")
    p_py.add_argument("--beam", type=int, default=16)
    p_py.add_argument("--topk", type=int, default=10)
    p_py.add_argument("--shard", default="0/1")

    p_m = sub.add_parser("merge-zh-pinyin-dev")
    p_m.add_argument("--shards", type=Path, nargs="+", required=True)
    p_m.add_argument("--frozen", type=Path, required=True)
    p_m.add_argument("--out", type=Path, required=True)

    p_pr = sub.add_parser("zh-predict-dev")
    p_pr.add_argument("--checkpoint", type=Path, required=True)
    p_pr.add_argument("--tokenizer", type=Path, required=True)
    p_pr.add_argument("--out", type=Path, required=True)
    p_pr.add_argument("--device", default="cuda")
    p_pr.add_argument("--tracks", choices=("all", "a"), default="all")
    p_pr.add_argument("--limit", type=int, default=0)

    args = parser.parse_args()
    if args.command == "zh-pinyin-dev":
        si, sn = (int(x) for x in args.shard.split("/"))
        res = eval_zh_pinyin_dev(
            args.checkpoint, args.tokenizer, args.readings, args.frozen, args.device, args.out,
            beam=args.beam, topk=args.topk, shard=(si, sn),
        )
        print(json.dumps({"inputs": res["inputs"], "prior_failures": res["prior_failures"],
                          "rescored_top1_1.60": res["tables_by_lambda"]["1.60"]["all"]["rescored_top1"]},
                         ensure_ascii=False))
    elif args.command == "merge-zh-pinyin-dev":
        res = merge_zh_pinyin_dev(args.shards, args.frozen, args.out)
        print(json.dumps({"inputs": res["inputs"], "prior_failures": res["prior_failures"],
                          "rescored_top1_1.60": res["tables_by_lambda"]["1.60"]["all"]["rescored_top1"]},
                         ensure_ascii=False))
    else:
        res = eval_zh_predict_dev(
            args.checkpoint, args.tokenizer, args.out, device=args.device, tracks=args.tracks, limit=args.limit
        )
        print(json.dumps({"track_a_top3": res["track_a"]["top3"],
                          **({"track_b_chosen": res["track_b"]["chosen"]} if "track_b" in res else {})},
                         ensure_ascii=False))


if __name__ == "__main__":
    main()
