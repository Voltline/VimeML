"""Build, freeze and report the new-word set ime-pinyin-zh-newword-v1 (src/vimeml/benchmarks/newword_zh.py;
docs/zh-CN/zh/training/training-zh-newword-plan.md, 4.1).

usage:
  python -X utf8 scripts/zh/benchmarks/prepare_newword_zh.py build OUT
      [--source colloq=outputs/benchmarks/ime-pinyin-zh-colloq-v1/frozen-r1
       --source public=outputs/benchmarks/ime-pinyin-zh-v1/frozen-r1] [--split development]
      writes OUT/records.jsonl, OUT/items.jsonl (targets and b contexts, input to screen_overlap_zh.py) and
      OUT/manifest.json; reads the slot lexicon's held-out part only
  python -I -X utf8 scripts/zh/benchmarks/screen_overlap_zh.py OUT/items.jsonl OUT/overlap <training corpus files>
  python -X utf8 scripts/zh/benchmarks/prepare_newword_zh.py freeze OUT FROZEN
      drops every cluster with a flagged item; writes FROZEN/{split}.jsonl, FROZEN/{split}-contexts.jsonl and
      FROZEN/manifest.json (pinyin_gen_zh.py run --frozen FROZEN reads them)
  python -X utf8 scripts/zh/benchmarks/prepare_newword_zh.py report FROZEN --run NAME=RUN_DIR ... [--base NAME]

The test version is built the same way from the r2 colloquial and public pinyin tests of Loop20M-v2 Phase 0d
(--split test with those frozen directories) and frozen before any confirmation run reads it.
"""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import sys
import warnings

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/zh/benchmarks"))
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore", category=UserWarning)
import prepare_pinyin_ime_zh as P  # noqa: E402
from vimeml.benchmarks import newword_zh as N  # noqa: E402
from vimeml.benchmarks.pinyin_gen_zh import read_jsonl  # noqa: E402
from vimeml.posttraining import zh_slot  # noqa: E402
from vimeml.posttraining.zh_readings import ReadingTable  # noqa: E402

VERSION = "ime-pinyin-zh-newword-v1-r1"
SEED = 20261206
SOURCES = {"colloq": "outputs/benchmarks/ime-pinyin-zh-colloq-v1/frozen-r1",
           "public": "outputs/benchmarks/ime-pinyin-zh-v1/frozen-r1"}
LEXICON = "artifacts/training-data/zh-slot-lexicon/lexicon.json"
READINGS = "outputs/zh-readings/dict/vime_pinyin.dict.yaml"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def counts(records):
    c = collections.Counter()
    for r in records:
        c[f"{r['subset']}/sentences"] += 1
        c[f"{r['subset']}/{r['source']}"] += 1
        c[f"{r['subset']}/inputs"] += 1 + len(r["abbreviations"])
        for s in r["slots"][:1]:
            c[f"{r['subset']}/class-{s['class']}"] += 1
            c[f"{r['subset']}/tier-{s['tier']}"] += 1
        c[f"{r['subset']}/repeated-slot"] += len(r["slots"]) > 1
    return dict(sorted(c.items()))


def _rel_dir(raw_dir):
    p = Path(raw_dir)
    if p.is_absolute():
        return p.resolve().relative_to(ROOT.resolve()).as_posix()
    return p.as_posix()


def build(args):
    import jieba
    jieba.setLogLevel(60)
    out = Path(args.out)
    out.mkdir(parents=True)
    sources = dict(SOURCES)
    if args.source:
        sources = {n: _rel_dir(d) for n, d in (s.split("=", 1) for s in args.source)}
    if args.split == "test" and any(Path(d).name != "frozen-r2" for d in sources.values()):
        raise SystemExit("the test version is built from the r2 tests of Loop20M-v2 Phase 0d (frozen-r2)")
    version = "ime-pinyin-zh-newword-v1-r2" if args.split == "test" else VERSION
    lexicon_path, readings = ROOT / args.lexicon, ROOT / args.readings
    data = json.loads(lexicon_path.read_text("utf-8"))
    lexicon = zh_slot.SlotLexicon(data, "eval", eval_tiers=("rare",))
    table = ReadingTable(readings)
    loaded = {name: read_jsonl(ROOT / d / f"{args.split}.jsonl") for name, d in sources.items()}
    records, stats = N.build_records(loaded, table, lexicon, jieba, SEED, P.record)
    for r in records:
        r["split"] = args.split
    items = []
    for r in records:
        if r["subset"] == "a":
            items.append(dict(id=r["id"], source=r["source"], split=args.split, message=r["text"],
                              span=[0, len(r["text"])], target=r["text"]))
        elif r["subset"] == "b":
            items.append(dict(id=r["id"] + "#context", source=r["source"], split=args.split, message=r["infield"],
                              span=[0, len(r["infield"])], target=r["infield"]))
    P.write(out / "records.jsonl", records)
    P.write(out / "items.jsonl", items)
    manifest = dict(version=version + "-draft", seed=SEED, split=args.split,
                    sources={n: {"frozen": d, "manifest_sha256": sha(ROOT / d / "manifest.json")}
                             for n, d in sources.items()},
                    lexicon_sha256=sha(lexicon_path), readings_sha256=sha(readings), jieba=zh_slot.jieba_version(),
                    eval_tiers=["rare"], build=stats, counts=counts(records), python=sys.version.split()[0])
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in ("build", "counts")}, ensure_ascii=False, indent=1))


def freeze(args):
    draft, out = Path(args.draft), Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} exists; use a new directory")
    summary = json.loads((draft / "overlap/overlap-summary.json").read_text(encoding="utf-8"))
    flagged = {json.loads(l)["id"].split("#")[0] for l in open(draft / "overlap/overlap.jsonl", encoding="utf-8")
               if l.strip()}
    records = read_jsonl(draft / "records.jsonl")
    dropped = {r["cluster"] for r in records if r["id"] in flagged}
    kept = [r for r in records if r["cluster"] not in dropped]
    draft_manifest = json.loads((draft / "manifest.json").read_text(encoding="utf-8"))
    split = draft_manifest["split"]
    version = draft_manifest["version"].removesuffix("-draft")
    out.mkdir(parents=True)
    P.write(out / f"{split}.jsonl", kept)
    P.write(out / f"{split}-contexts.jsonl", [dict(id=r["id"], infield=r["infield"]) for r in kept])
    digests = {name: sha(out / name) for name in (f"{split}.jsonl", f"{split}-contexts.jsonl")}
    manifest = dict(version=version, **{k: draft_manifest[k] for k in
                                        ("seed", "split", "sources", "lexicon_sha256", "readings_sha256", "jieba",
                                         "eval_tiers", "build")},
                    overlap=dict(min_len=summary["min_len"], corpus_docs=sum(summary["corpus_docs"].values()),
                                 screened=summary["screened"], dropped_clusters=len(dropped)),
                    counts=counts(kept),
                    labels="pinyin-set sentences with one slot word replaced by a held-out lexicon word (readings: "
                           "the record's syllables outside the slot, the lexicon's inside); keys as ime-pinyin-zh-v1",
                    sha256=digests, python=sys.version.split()[0])
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in ("overlap", "counts")}, ensure_ascii=False, indent=1))


def report(args):
    frozen = Path(args.frozen)
    manifest = json.loads((frozen / "manifest.json").read_text(encoding="utf-8"))
    records = {r["id"]: r for r in read_jsonl(frozen / f"{manifest['split']}.jsonl")}
    runs = {}
    for item in args.run:
        name, directory = item.split("=", 1)
        runs[name] = read_jsonl(Path(directory) / "rows.jsonl")
    text = N.report(runs, records, args.lam, args.base)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("build")
    p.add_argument("out")
    p.add_argument("--source", action="append", help="NAME=FROZEN_DIR (repeat); default colloq and public r1")
    p.add_argument("--split", default="development", choices=("development", "test"))
    p.add_argument("--lexicon", default=LEXICON)
    p.add_argument("--readings", default=READINGS)
    p = commands.add_parser("freeze")
    p.add_argument("draft")
    p.add_argument("out")
    p = commands.add_parser("report")
    p.add_argument("frozen")
    p.add_argument("--run", action="append", required=True)
    p.add_argument("--base")
    p.add_argument("--lam", type=float, default=1.6)
    p.add_argument("--out")
    args = parser.parse_args()
    {"build": build, "freeze": freeze, "report": report}[args.command](args)


if __name__ == "__main__":
    main()
