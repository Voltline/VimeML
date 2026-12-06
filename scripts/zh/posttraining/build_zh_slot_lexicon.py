"""Count slot words over the slot stores' training documents and build the replacement lexicon
(docs/zh-CN/zh/training/training-zh-newword-plan.md, 2.2).

Each source is a mode = "slot" data config (configs/zh/data-zh-slot-*.toml); its train split is read with the
same document selection the slot store uses (zh_pinyin_data.count). Counts are saved per source
(counts-<name>.tsv.gz) and merged; --reuse-counts rebuilds the lexicon from saved counts (remove lexicon.json
first). f_rare = 0 picks the
smallest count at which words of at least that count cover common_token_share of the n-word slot tokens.

Writes lexicon.json (zh_slot.LEXICON_FORMAT), report.json (counts per class above thresholds, the chosen
f_rare, lexicon stats, source identities) and preview.json (a sample of words per class and tier, for a
local spot check only).

usage:
  python -I -X utf8 scripts/zh/posttraining/build_zh_slot_lexicon.py
  python -I -X utf8 scripts/zh/posttraining/build_zh_slot_lexicon.py --reuse-counts
  python -I -X utf8 scripts/zh/posttraining/build_zh_slot_lexicon.py --smoke --max-row-groups 1 --output OUT
"""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import random
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from vimeml.posttraining import zh_slot  # noqa: E402
from vimeml.posttraining.zh_pinyin_data import count  # noqa: E402
from vimeml.posttraining.zh_readings import ReadingTable  # noqa: E402
from vimeml.tokenizer.zh13 import export_identity, sha256, write_json  # noqa: E402

THRESHOLDS = (1, 2, 3, 5, 10, 20, 50, 100, 200, 500, 1000, 5000)


def source_config(path):
    config = tomllib.loads(Path(path).read_text("utf-8"))
    config["tokenizer"] = str(ROOT / config["tokenizer"])
    config["readings"] = str(ROOT / config["readings"])
    if "pools_dir" in config:
        config["pools_path"] = str(ROOT / config["pools_dir"] / "pools.json")
    return config


def save_counts(path, counts):
    with gzip.open(path, "wt", encoding="utf-8", newline="\n") as out:
        for (cls, word), n in sorted(counts.items()):
            out.write(f"{cls}\t{word}\t{n}\n")


def load_counts(path):
    counts = Counter()
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            cls, word, n = line.rstrip("\n").split("\t")
            counts[cls, word] += int(n)
    return counts


def choose_f_rare(counts, share):
    """Going down the n words by count, the count of the word at which the cumulative token share first
    reaches `share` (at least 2): words counted at least that often are common, the rest rare."""
    values = sorted((n for (cls, _), n in counts.items() if cls == "N"), reverse=True)
    total, running = sum(values), 0
    for n in values:
        running += n
        if running >= share * total:
            return max(n, 2)
    return 2


def report_counts(counts):
    out = {}
    for cls in sorted({c for c, _ in counts}):
        values = [n for (c, _), n in counts.items() if c == cls]
        total = sum(values)
        out[cls] = {"words": len(values), "tokens": total,
                    "at_least": {t: {"words": sum(1 for n in values if n >= t),
                                     "token_share": round(sum(n for n in values if n >= t) / total, 4) if total else 0}
                                 for t in THRESHOLDS}}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/zh/data-zh-slot-lexicon.toml")
    parser.add_argument("--reuse-counts", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--max-row-groups", type=int, default=0)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int)
    args = parser.parse_args()
    config = tomllib.loads(args.config.read_text("utf-8"))
    formal = ROOT / config["output_dir"]
    if args.smoke:
        if args.output is None or args.output.resolve() == formal.resolve():
            parser.error("--smoke needs an --output outside output_dir")
    elif args.max_row_groups or args.output:
        parser.error("--max-row-groups/--output need --smoke")
    out = args.output or formal
    out.mkdir(parents=True, exist_ok=True)
    if (out / "lexicon.json").exists():
        parser.error(f"{out / 'lexicon.json'} exists; remove it first")
    counts, sources, readings = Counter(), {}, None
    for name, path in config["sources"].items():
        source = source_config(ROOT / path)
        if source.get("mode") != "slot":
            parser.error(f"{path} is not a mode = 'slot' data config")
        if readings not in (None, source["readings"]):
            parser.error("sources use different reading tables")
        readings = source["readings"]
        if sha256(readings) != source["readings_sha256"]:
            parser.error("reading table identity mismatch")
        if args.workers:
            source["workers"] = args.workers
        export = ROOT / source["export_dir"]
        saved = out / f"counts-{name}.tsv.gz"
        if args.reuse_counts:
            part, stats = load_counts(saved), json.loads((out / f"counts-{name}.json").read_text("utf-8"))
        else:
            part, stats = count(source, export, args.max_row_groups)
            save_counts(saved, part)
            write_json(out / f"counts-{name}.json", stats)
        counts.update(part)
        identity = export_identity(export)
        sources[name] = {"config": path, "config_sha256": sha256(ROOT / path), "label": source["label"],
                         "export": {k: v for k, v in identity.items() if k != "sums"},
                         "document_share": source["slot"].get("document_share", 1.0),
                         "counts_sha256": sha256(saved), "stats": stats}
        print(f"{name}: {len(part)} slot words", flush=True)
    settings = dict(config["settings"])
    if not settings["f_rare"]:
        settings["f_rare"] = choose_f_rare(counts, settings["common_token_share"])
    table = ReadingTable(readings)
    lexicon = zh_slot.build_lexicon(counts, table, settings)
    write_json(out / "lexicon.json", lexicon)
    rng = random.Random(0)
    preview = {cls: {tier: rng.sample(words, min(30, len(words))) for tier, words in tiers.items()}
               for cls, tiers in lexicon["classes"].items()}
    preview["PER"] = {"eval": lexicon["names"]["eval"][:30], "given": lexicon["names"]["given"][:60]}
    write_json(out / "preview.json", preview)
    write_json(out / "report.json", {
        "lexicon_sha256": sha256(out / "lexicon.json"), "settings": settings, "stats": lexicon["stats"],
        "counts": report_counts(counts), "sources": sources, "jieba": zh_slot.jieba_version(),
        "readings_sha256": sha256(readings), "max_row_groups": args.max_row_groups,
        "code_sha256": {p: sha256(ROOT / p) for p in ("src/vimeml/posttraining/zh_slot.py",
                                                      "src/vimeml/posttraining/zh_pinyin_data.py",
                                                      "scripts/zh/posttraining/build_zh_slot_lexicon.py")},
        "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest()})
    print(json.dumps({"f_rare": settings["f_rare"], "lexicon_sha256": sha256(out / "lexicon.json"),
                      **lexicon["stats"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
