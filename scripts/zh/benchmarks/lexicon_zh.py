"""Build evaluation user lexicons and report hit-subset metrics for lexicon-prompted zh models
(docs/zh-CN/zh/training/training-zh-lexicon-plan.md).

Development only; never reads test or blind splits.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from vimeml.benchmarks import pinyin_gen_zh as P  # noqa: E402
from vimeml.posttraining import zh_lexicon  # noqa: E402
from vimeml.posttraining.zh_readings import ReadingTable  # noqa: E402


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write_tsv(path, rows):
    path.write_text("".join(f"{w}\t{rd}\t1\n" for w, rd in rows), encoding="utf-8", newline="\n")
    return _sha(path)


def prepare_userdbs(args):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    table = ReadingTable(ROOT / args.readings)
    lex_data = json.loads((ROOT / args.lexicon).read_text("utf-8"))
    nw_recs = P.read_jsonl(ROOT / args.newword_frozen / "development.jsonl")
    co_recs = P.read_jsonl(ROOT / args.colloq_frozen / "development.jsonl")

    nw_rows, nw_stats = zh_lexicon.build_newword_userdb(nw_recs, table, lex_data, total_words=args.total_words)
    hit_rows, noise_rows, co_stats = zh_lexicon.build_colloq_userdbs(co_recs, table)

    manifest = {
        "newword_userdb": {
            "file": "newword-userdb.txt",
            "sha256": _write_tsv(out_dir / "newword-userdb.txt", nw_rows),
            "stats": nw_stats,
        },
        "colloq_hit": {
            "file": "colloq-hit.txt",
            "sha256": _write_tsv(out_dir / "colloq-hit.txt", hit_rows),
            "count": len(hit_rows),
        },
        "colloq_noise": {
            "file": "colloq-noise.txt",
            "sha256": _write_tsv(out_dir / "colloq-noise.txt", noise_rows),
            "count": len(noise_rows),
        },
        "colloq_source_stats": co_stats,
        "lexicon_sha256": _sha(ROOT / args.lexicon),
        "readings_sha256": _sha(ROOT / args.readings),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


def report_colloq_hit(args):
    records = P.read_jsonl(ROOT / args.frozen / "development.jsonl")
    hit_words = {
        line.split("\t")[0].strip()
        for line in Path(args.userdb).read_text("utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    }
    hit_ids = {r["id"] for r in records if any(w["text"] in hit_words for w in r["words"])}
    runs = {name: P.read_jsonl(Path(d) / "rows.jsonl") for item in args.run for name, d in [item.split("=", 1)]}
    lam = args.lam
    out = {"hit_sentences": len(hit_ids), "total_sentences": len(records), "runs": {}, "paired_vs_base": {}}
    for name, rows in runs.items():
        all_tbl = P.table(rows, lam)
        sub_rows = [r for r in rows if r["id"] in hit_ids]
        sub_tbl = P.table(sub_rows, lam)
        out["runs"][name] = {"all": all_tbl, "hit_subset": sub_tbl}
    if args.base and args.base in runs:
        base_rows = runs[args.base]
        base_sub = [r for r in base_rows if r["id"] in hit_ids]
        for name, rows in runs.items():
            if name == args.base:
                continue
            sub_rows = [r for r in rows if r["id"] in hit_ids]
            out["paired_vs_base"][name] = {
                "all": P.sign_flip(base_rows, rows, lam, lam),
                "hit_subset_all": P.sign_flip(base_sub, sub_rows, lam, lam),
                "hit_subset_full": P.sign_flip(
                    [r for r in base_sub if r["kind"] == "full"],
                    [r for r in sub_rows if r["kind"] == "full"],
                    lam,
                    lam,
                ),
            }
    if args.out:
        Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare-userdbs")
    p.add_argument("--out-dir", default="outputs/eval-zh/lexicon-v1/userdbs")
    p.add_argument("--total-words", type=int, default=1000)
    p.add_argument("--lexicon", default="artifacts/training-data/zh-slot-lexicon/lexicon.json")
    p.add_argument("--readings", default="outputs/zh-readings/dict/vime_pinyin.dict.yaml")
    p.add_argument("--newword-frozen", default="outputs/benchmarks/ime-pinyin-zh-newword-v1/frozen-r1")
    p.add_argument("--colloq-frozen", default="outputs/benchmarks/ime-pinyin-zh-colloq-v1/frozen-r1")
    r = sub.add_parser("report-colloq-hit")
    r.add_argument("--userdb", required=True)
    r.add_argument("--run", action="append", required=True)
    r.add_argument("--base", required=True)
    r.add_argument("--frozen", default="outputs/benchmarks/ime-pinyin-zh-colloq-v1/frozen-r1")
    r.add_argument("--lam", type=float, default=1.6)
    r.add_argument("--out")
    args = parser.parse_args()
    {"prepare-userdbs": prepare_userdbs, "report-colloq-hit": report_colloq_hit}[args.command](args)


if __name__ == "__main__":
    main()
