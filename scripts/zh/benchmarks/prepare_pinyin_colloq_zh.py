"""Build the colloquial pinyin-generation set ime-pinyin-zh-colloq-v1 (the primary metric of the v2-20m
colloquial post-training). Same record format as ime-pinyin-zh-v1, so pinyin_gen_zh.py runs it with --frozen.

usage:
  python -X utf8 scripts/zh/benchmarks/prepare_pinyin_colloq_zh.py build OUT
      writes OUT/items.jsonl (input to screen_overlap_zh.py), OUT/records.jsonl, OUT/contexts.jsonl
  python -I -X utf8 scripts/zh/benchmarks/screen_overlap_zh.py OUT/items.jsonl OUT/overlap \\
      outputs/zh-corpus/export-r1/train/*.parquet outputs/zh-corpus/lccc-v2/train.jsonl \\
      outputs/zh-corpus/chat-ext-v2/*/train.jsonl
  python -X utf8 scripts/zh/benchmarks/prepare_pinyin_colloq_zh.py freeze OUT FROZEN
      drops every flagged item; writes FROZEN/{development,test}.jsonl, FROZEN/{development,test}-contexts.jsonl
      and FROZEN/manifest.json

Sources (all evaluation-only splits, never in any training mix):
  lccc    LCCC test (outputs/zh-corpus/lccc-v2/test.jsonl), one message per dialogue
  r1      export-r1 paragraphs in the zh-colloq heldout split with p_chat >= P_CHAT (zh_colloq.py select),
          one paragraph per document, only documents outside the zh13 pool P1 (the 20M and the 200M teacher
          pretrained on P1 only, and the pinyin data r1 is drawn from it); overlap screening skips the item's
          own document (own_doc) and still counts every other
  douban, mmchat, tieba
          chat-ext-v2 heldout turns that passed the LLM quality screen; one message per dialogue,
          tieba up to TIEBA_PER_POST per post (its heldout split has only 45 posts)

Items: as ime-pinyin-zh-v1 (prepare_pinyin_ime_zh.py): a clause is a maximal Han run bounded by message ends or
punctuation, not starting with a predict-set particle, each clause text once; readings kept only where pypinyin,
pypinyin over jieba and g2pM agree; keys are full pinyin, all initials and up to four mixed abbreviations.
Differences: clauses are 4-20 characters (buckets 4-7, 8-12, 13-20, rotating), and every other item prefers a
clause ending in a sentence-final particle (FINAL): such an item skips groups without one, and the preference
is dropped only after every group was tried, so the "final particle" stratum is about half the set. Context is infield only (the text before the clause in its
own message, contexts_pinyin_ime_zh.infield): the keyboard sees nothing of earlier turns.
Splits: development/test by a seeded hash, half each. Test is held back for the confirmation run.
"""
import argparse
import collections
import hashlib
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/zh/benchmarks"))
sys.path.insert(0, str(ROOT / "scripts/zh/corpus"))
sys.path.insert(0, str(ROOT / "src"))
import prepare_pinyin_ime_zh as P  # noqa: E402
from contexts_pinyin_ime_zh import infield  # noqa: E402

VERSION = "ime-pinyin-zh-colloq-v1-r1"
SEED = 20261122
BUCKETS = ((4, 7), (8, 12), (13, 20))
FINAL = set("吧呢啊嘛呀啦哦呗咯嘞噢哇喔呐咩")
P_CHAT = 0.7
TIEBA_PER_POST = 8
PER_SOURCE = {"lccc": 600, "r1": 600, "douban": 300, "mmchat": 300, "tieba": 200}
RELEASES = {
    "r1": {"version": VERSION, "seed": SEED, "per_source": PER_SOURCE, "exclude": ()},
    "r2": {
        "version": "ime-pinyin-zh-colloq-v1-r2",
        "seed": 20261208,
        "per_source": {"lccc": 600, "r1": 600, "douban": 400, "mmchat": 400},
        "exclude": (
            "outputs/benchmarks/ime-pinyin-zh-colloq-v1/draft-r1",
            "outputs/benchmarks/ime-pinyin-zh-colloq-v1/frozen-r1",
        ),
    },
}
LCCC = ROOT / "outputs/zh-corpus/lccc-v2/test.jsonl"
SELECT = ROOT / "outputs/zh-colloq/select-r1"
CHAT_EXT = ROOT / "outputs/zh-corpus/chat-ext-v2"
SCREEN = ROOT / "outputs/zh-colloq/screen"
POOLS = ROOT / "artifacts/training-data/zh13-pools/pools.json"


def load_excluded_groups(dirs):
    used = set()
    for raw_dir in dirs:
        d = Path(raw_dir)
        if not d.is_absolute():
            d = ROOT / d
        rec_file = d / "records.jsonl"
        if rec_file.exists():
            with open(rec_file, encoding="utf-8") as stream:
                for line in stream:
                    if line.strip():
                        r = json.loads(line)
                        used.add((r["source"], str(r["group"])))
        elif d.name.startswith("draft"):
            raise SystemExit(f"missing draft exclusions: {rec_file}")
        else:
            for split in ("development", "test"):
                sp_file = d / f"{split}.jsonl"
                if sp_file.exists():
                    with open(sp_file, encoding="utf-8") as stream:
                        for line in stream:
                            if line.strip():
                                r = json.loads(line)
                                used.add((r["source"], str(r["group"])))
    return used


def text_id(t):
    return hashlib.sha1(t.encode()).hexdigest()[:16]


def screened_ok(source):
    paths = sorted(SCREEN.glob(f"{source}-heldout-screen-*.jsonl")) or sorted(SCREEN.glob(f"{source}*-screen-*.jsonl"))
    ok = set()
    for path in paths:
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            if r["ok"]:
                ok.add(r["id"])
    return ok


def units(source):
    """(unit key, group key, message text) in a fixed order; group = the dialogue or document."""
    if source == "lccc":
        for line in open(LCCC, encoding="utf-8"):
            r = json.loads(line)
            yield f'{r["dialogue"]}/{r["turn"]}', str(r["dialogue"]), r["text"]
    elif source == "r1":
        import pyarrow.parquet as pq
        from vimeml.tokenizer.encode_zh13 import doc_hash
        pools = json.loads(POOLS.read_text(encoding="utf-8"))
        p1, label = pools["thresholds"]["p1"], pools["labels"]["pool"]
        for path in sorted(SELECT.glob("*.parquet")):
            t = pq.read_table(path, columns=["id", "para", "text", "p_chat", "split"]).to_pylist()
            for r in t:
                if r["split"] == "heldout" and r["p_chat"] >= P_CHAT and doc_hash(label, r["id"]) >= p1:
                    yield f'{r["id"]}#{r["para"]}', r["id"], r["text"]
    else:
        ok = screened_ok(source)
        for line in open(CHAT_EXT / source / "heldout.jsonl", encoding="utf-8"):
            r = json.loads(line)
            if text_id(r["text"]) in ok:
                yield f'{r["dialogue"]}/{r["turn"]}', str(r["dialogue"]), r["text"]


def build(args):
    cfg = RELEASES[args.release]
    seed = cfg["seed"]
    per_source = cfg["per_source"]
    exclude_dirs = tuple(args.exclude) if args.exclude else cfg["exclude"]
    used_r1 = load_excluded_groups(exclude_dirs) if exclude_dirs else set()
    predict, standard = P.load("prepare_predict_ime_zh"), P.load("prepare_standard_ime_zh")
    out = Path(args.out)
    out.mkdir(parents=True)
    reader = standard.Reader()
    seen_text, records, stats = set(), [], collections.defaultdict(collections.Counter)
    for source, want_n in per_source.items():
        rng = random.Random(f"{seed}/{source}")
        groups = collections.defaultdict(list)
        excluded = set()
        for key, group, text in units(source):
            if (source, str(group)) in used_r1:
                excluded.add(str(group))
                continue
            groups[group].append((key, predict.norm(text)))
        order = sorted(groups)
        rng.shuffle(order)
        cap = TIEBA_PER_POST if source == "tieba" else 1
        stats[source]["groups"] = len(order)
        if used_r1:
            stats[source]["used_by_r1"] = len(excluded)
        made = 0
        taken = collections.Counter()
        # phase 0: an item that prefers a final particle skips groups without one (the group stays available);
        # phase 1, only if phase 0 ran out of groups: the preference may be dropped
        for phase in (0, 1):
            rounds = 0
            while made < want_n and rounds < cap:
                rounds += 1
                for group in order:
                    if made >= want_n:
                        break
                    if taken[group] >= rounds:
                        continue
                    bucket = BUCKETS[made % len(BUCKETS)]
                    prefer_final = made % 2 == 0
                    options = []
                    for key, text in groups[group]:
                        if not 2 <= len(text) <= 300:
                            continue
                        for s, e in P.clauses(text, set(), predict.HAN):
                            c = text[s:e]
                            if 4 <= len(c) <= 20 and c[0] not in predict.PARTICLES and c not in seen_text:
                                options.append((key, text, s, c))
                    rng.shuffle(options)
                    pick = None
                    for relax in (0, 1, 2)[:2 + phase]:
                        for key, text, s, c in options:
                            if relax < 2 and prefer_final and c[-1] not in FINAL:
                                continue
                            if relax < 1 and not bucket[0] <= len(c) <= bucket[1]:
                                continue
                            syllables, readers = reader.readings(c)
                            if syllables is None or any(len(set(v)) > 1 for v in zip(*readers)):
                                stats[source]["reading_disagreement"] += 1
                                continue
                            pick = (key, text, s, c, syllables)
                            break
                        if pick:
                            stats[source][f"phase{phase}_relax{relax}"] += 1
                            break
                    if pick is None:
                        if phase == 0 and prefer_final:
                            stats[source]["skipped_no_final"] += 1
                            continue
                        stats[source]["no_clause"] += 1
                        taken[group] = cap  # nothing usable left in this group
                        continue
                    key, text, s, c, syllables = pick
                    seen_text.add(c)
                    taken[group] += 1
                    rec = P.record(c, syllables, reader.jieba, rng)
                    records.append(dict(source=source, unit=key, group=group, message=text, span=[s, s + len(c)],
                                        infield=infield(text[:s]), final_particle=c[-1] in FINAL, **rec))
                    made += 1
        if made < want_n:
            raise SystemExit(f"{source}: only {made} usable items")
        stats[source]["items"] = made
    for source in per_source:
        rows = sorted((r for r in records if r["source"] == source),
                      key=lambda r: hashlib.sha256(f'{seed}/{r["group"]}'.encode()).hexdigest())
        for n, r in enumerate(rows):
            r["split"] = ("development", "test")[n % 2]
            r["id"] = f'zh-colloq-{source}-{hashlib.sha256(f'{source}|{r["unit"]}|{r["span"][0]}'.encode()).hexdigest()[:10]}'
    records.sort(key=lambda r: r["id"])
    if len({r["id"] for r in records}) != len(records):
        raise SystemExit("duplicate ids")
    P.write(out / "items.jsonl", [dict(id=r["id"], source=r["source"], split=r["split"], message=r["message"],
                                       span=r["span"], target=r["text"],
                                       **({"own_doc": r["group"]} if r["source"] == "r1" else {})) for r in records])
    P.write(out / "records.jsonl", records)
    manifest = dict(version=cfg["version"] + "-draft", seed=seed, per_source=per_source, p_chat=P_CHAT,
                    build={k: dict(v) for k, v in stats.items()}, counts=counts(records),
                    python=sys.version.split()[0])
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=1))


def counts(records):
    c = collections.Counter()
    for r in records:
        sp = r["split"]
        c[f"{sp}/sentences"] += 1
        c[f'{sp}/source-{r["source"]}'] += 1
        c[f"{sp}/final-particle"] += r["final_particle"]
        c[f"{sp}/with-infield"] += bool(r["infield"])
        c[f"{sp}/length-" + next(f"{lo}-{hi}" for lo, hi in BUCKETS if lo <= r["length"] <= hi)] += 1
        for a in r["abbreviations"]:
            c[f"{sp}/{P.kind(r, a)}"] += 1
    return dict(sorted(c.items()))


def freeze(args):
    draft, out = Path(args.draft), Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} exists; use a new directory")
    summary = json.loads((draft / "overlap/overlap-summary.json").read_text(encoding="utf-8"))
    flagged = {json.loads(l)["id"] for l in open(draft / "overlap/overlap.jsonl", encoding="utf-8") if l.strip()}
    records = [json.loads(l) for l in open(draft / "records.jsonl", encoding="utf-8") if l.strip()]
    kept = [r for r in records if r["id"] not in flagged]
    out.mkdir(parents=True)
    digests = {}
    for split in ("development", "test"):
        rows = [r for r in kept if r["split"] == split]
        P.write(out / f"{split}.jsonl", rows)
        P.write(out / f"{split}-contexts.jsonl", [dict(id=r["id"], infield=r["infield"]) for r in rows])
        for name in (f"{split}.jsonl", f"{split}-contexts.jsonl"):
            digests[name] = hashlib.sha256((out / name).read_bytes()).hexdigest()
    draft_manifest = json.loads((draft / "manifest.json").read_text(encoding="utf-8"))
    by_source = collections.Counter(r["source"] for r in records if r["id"] in flagged)
    version = draft_manifest["version"].removesuffix("-draft")
    manifest = dict(version=version, seed=draft_manifest["seed"], per_source=draft_manifest["per_source"],
                    p_chat=draft_manifest["p_chat"], build=draft_manifest["build"],
                    overlap=dict(min_len=summary["min_len"], corpus_docs=sum(summary["corpus_docs"].values()),
                                 screened=summary["screened"], dropped=len(flagged), dropped_by_source=dict(by_source)),
                    counts=counts(kept),
                    labels="source text; readings automatic (pypinyin, pypinyin over jieba, g2pM agree); "
                           "abbreviations synthetic (all initials, then word level p=0.5); context infield only",
                    sha256=digests, python=sys.version.split()[0])
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in ("overlap", "counts")}, ensure_ascii=False, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("build")
    p.add_argument("out")
    p.add_argument("--release", choices=tuple(RELEASES), default="r1")
    p.add_argument("--exclude", action="append", default=[])
    p = commands.add_parser("freeze")
    p.add_argument("draft")
    p.add_argument("out")
    args = parser.parse_args()
    {"build": build, "freeze": freeze}[args.command](args)


if __name__ == "__main__":
    main()
