"""New-word set ime-pinyin-zh-newword-v1 (docs/zh-CN/zh/training/training-zh-newword-plan.md, 4.1 and guard 1).

Built from frozen pinyin-set records (ime-pinyin-zh-colloq-v1 and ime-pinyin-zh-v1 development). In each
sentence the slots of zh_slot are tagged against the Rime readings; one slot word (every occurrence) is
replaced by a held-out word of its class from the slot lexicon (synthetic names for PER, rare-tier corpus words
for LOC / ORG / TERM), never a word the training draws can return. Readings: the record's own syllables
outside the slot, the lexicon reading inside. Keys: full pinyin plus abbreviations, built as in
prepare_pinyin_ime_zh.record. Three subsets per sentence, sharing one cluster id (the source record id):

  a   the replaced sentence, no context
  b   the same target, context = another sentence of the set with a slot of the same class replaced by the
      same new word (only where such a partner exists)
  o   the original sentence, no context (guard 1: does the model start to prefer rare strings in slots?)

Records carry `subset`, `cluster` and `slots` [{start, end, word, class, tier, original}]; the report reads
pinyin_gen_zh rows: rescored Top-1 (λ = 1.6) per subset, new-word hit (the slot word right in the rescored
Top-1), and paired sentence-cluster sign-flip tests against a base run.
"""
from collections import Counter
import random

from vimeml.benchmarks.pinyin_gen_zh import PERMUTATIONS, SIGN_FLIP_SEED, hit, ranked
from vimeml.posttraining import zh_slot

SUBSETS = ("a", "b", "o")


def _choose(rng, text, table, lexicon, cls=None):
    """One groups() entry (word, cls, spans) of text, of class cls if given, or None."""
    candidates = zh_slot.groups(text, zh_slot.find_slots(text, table, lexicon.common_nouns))
    if cls is not None:
        candidates = [g for g in candidates if g[1] == cls]
    if not candidates:
        return None
    return rng.choice(candidates)


def _apply(text, syllables, spans, word, reading):
    """Replace every span of text (and its syllables) by word / reading; new spans in new coordinates."""
    out_text, out_syl, new_spans, last, shift = [], [], [], 0, 0
    for a, b in sorted(spans):
        out_text.append(text[last:a])
        out_syl += syllables[last:a]
        out_text.append(word)
        out_syl += list(reading)
        new_spans.append((a + shift, a + shift + len(word)))
        shift += len(word) - (b - a)
        last = b
    out_text.append(text[last:])
    out_syl += syllables[last:]
    return "".join(out_text), out_syl, new_spans


def build_records(sources, table, lexicon, jieba, seed, make_record):
    """sources: {name: [record, ...]} (pinyin-set records with text and full_pinyin). lexicon: zh_slot.SlotLexicon
    on the "eval" part. make_record(text, syllables, jieba, rng) builds keys (prepare_pinyin_ime_zh.record).
    Returns (records, stats)."""
    stats = Counter()
    picked = []
    for name, records in sources.items():
        for record in records:
            text, syllables = record["text"], record["full_pinyin"].split()
            if len(syllables) != len(text):
                stats["skip_reading_length"] += 1
                continue
            rng = random.Random(f"{seed}/{record['id']}")
            group = _choose(rng, text, table, lexicon)
            if group is None:
                stats["no_slot"] += 1
                continue
            word, cls, spans = group
            got = None
            for _ in range(10):
                got = lexicon.draw(rng, cls, avoid={word})
                if got is None or (got[0] not in text and word not in got[0]):
                    break
            if got is None or got[0] in text or word in got[0]:
                stats[f"no_eval_word_{cls}"] += 1
                continue
            picked.append((name, record, rng, word, cls, spans, got))
            stats[f"replaced_{cls}"] += 1
    by_class = {}
    for i, item in enumerate(picked):
        by_class.setdefault(item[4], []).append(i)
    out = []
    for i, (name, record, rng, word, cls, spans, (new, reading, tier)) in enumerate(picked):
        text, syllables = record["text"], record["full_pinyin"].split()
        cluster = record["id"]
        new_text, new_syl, new_spans = _apply(text, syllables, spans, new, reading)
        slots = [{"start": a, "end": b, "word": new, "class": cls, "tier": tier, "original": word}
                 for a, b in new_spans]
        base = {"source": name, "cluster": cluster, "source_split": record.get("split", "development")}
        out.append(dict(base, id=f"nw-{cluster}-a", subset="a", infield="", slots=slots,
                        **make_record(new_text, new_syl, jieba, random.Random(f"{seed}/{cluster}/a"))))
        out.append(dict(base, id=f"nw-{cluster}-o", subset="o", infield="",
                        slots=[{"start": a, "end": b, "word": word, "class": cls, "tier": "original",
                                "original": word} for a, b in spans],
                        **make_record(text, syllables, jieba, random.Random(f"{seed}/{cluster}/o"))))
        partners = [j for j in by_class[cls] if j != i]
        rng.shuffle(partners)
        context = None
        for j in partners:
            other = picked[j][1]
            group = _choose(random.Random(f"{seed}/{cluster}/b/{other['id']}"), other["text"], table, lexicon, cls)
            if group is None or new in other["text"] or group[0] in new:
                continue
            context, _, _ = _apply(other["text"], other["full_pinyin"].split(), group[2], new, reading)
            break
        if context is None:
            stats["no_partner"] += 1
            continue
        out.append(dict(base, id=f"nw-{cluster}-b", subset="b", infield=context, slots=slots,
                        **make_record(new_text, new_syl, jieba, random.Random(f"{seed}/{cluster}/a"))))
        stats["with_partner"] += 1
    out.sort(key=lambda r: r["id"])
    return out, dict(sorted(stats.items()))


def word_hit(row, record, lam):
    """The slot word(s) of record right, in place, in the rescored Top-1 of row."""
    top = ranked(row, lam)[:1]
    if not top:
        return False
    return all(top[0][s["start"]:s["end"]] == s["word"] for s in record["slots"])


def paired(base, new, records, lam, metric):
    """Sentence-cluster sign-flip on inputs shared by both runs; metric(row, record, lam) -> bool."""
    key = lambda r: (r["id"], r["input"])  # noqa: E731
    b = {key(r): r for r in base}
    clusters, gained, lost, shared = {}, 0, 0, 0
    for r in new:
        o = b.get(key(r))
        if o is None:
            continue
        shared += 1
        rec = records[r["id"]]
        d = int(metric(r, rec, lam)) - int(metric(o, rec, lam))
        gained += d > 0
        lost += d < 0
        clusters[rec["cluster"]] = clusters.get(rec["cluster"], 0) + d
    values = list(clusters.values())
    observed = abs(sum(values))
    rng = random.Random(SIGN_FLIP_SEED)
    extreme = sum(abs(sum(v if rng.random() < 0.5 else -v for v in values)) >= observed
                  for _ in range(PERMUTATIONS))
    return {"inputs": shared, "clusters": len(values), "diff": 100 * (gained - lost) / max(shared, 1),
            "gained": gained, "lost": lost, "p": (extreme + 1) / (PERMUTATIONS + 1)}


def top1(row, record, lam):
    return hit(row, lam)


GROUPS = {"a+b": ("a", "b"), "a": ("a",), "b": ("b",), "o": ("o",)}


def report(runs, records, lam=1.6, base=None):
    """runs: {name: rows}; records: {id: record}. Markdown text."""
    lines = [f"# ime-pinyin-zh-newword-v1 development (λ = {lam})", "",
             "| run | subset | inputs | rescored Top-1 | new-word hit |", "|---|---|---:|---:|---:|"]
    for name, rows in runs.items():
        for group, subsets in GROUPS.items():
            part = [r for r in rows if records[r["id"]]["subset"] in subsets]
            if not part:
                continue
            t = 100 * sum(top1(r, records[r["id"]], lam) for r in part) / len(part)
            w = 100 * sum(word_hit(r, records[r["id"]], lam) for r in part) / len(part)
            lines.append(f"| {name} | {group} | {len(part)} | {t:.1f} | {w:.1f} |")
    if base:
        lines += ["", f"Paired against `{base}` (rescored; sentence-cluster sign-flip):", "",
                  "| run | subset | metric | diff | +/- | clusters | p |", "|---|---|---|---:|---|---:|---:|"]
        for name, rows in runs.items():
            if name == base:
                continue
            for group, subsets in GROUPS.items():
                pick = lambda rs: [r for r in rs if records[r["id"]]["subset"] in subsets]  # noqa: E731
                for label, metric in (("Top-1", top1), ("new-word hit", word_hit)):
                    s = paired(pick(runs[base]), pick(rows), records, lam, metric)
                    lines.append(f"| {name} | {group} | {label} | {s['diff']:+.1f} | +{s['gained']}/-{s['lost']} | "
                                 f"{s['clusters']} | {s['p']:.2g} |")
    return "\n".join(lines) + "\n"
