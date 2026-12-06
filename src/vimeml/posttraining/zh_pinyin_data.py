"""Build the pinyin-conditioned stores for the zh three-task model (stage 1).

Selection
    train: web/review documents in P1 (zh13 pools.json, label zh-v13-pool) outside the
    memorization probe, plus LCCC train utterances; without pools_path (export-r2, which has
    neither pools nor the probe) every train document is eligible, and a missing LCCC file
    is skipped; validation: every export validation
    document and LCCC validation utterance. u = doc_hash(label, id) / 2**64 (chat key
    "lccc/<dialogue>/<turn>"): u < plain_fraction -> plain, the next pinyin_fraction ->
    pinyin. Disjoint documents feed the two, so no paragraph is in both. chat_pinyin_repeats
    (default 1) gives each train chat utterance that many pinyin samples, seeds "<key>#r".

Stores (one directory each under output_dir)
    plain     BOS + paragraph + EOS cut into <=128-token windows, every target supervised
              (first = 1); windows shorter than plain_minimum_tokens are dropped
    full, mixed, initials, error
              [2,4]+context+[5]+keys+[6]+output+[3], first = index of the first output
              token; one sample per simplified paragraph or utterance, kind drawn from
              kind_weights (a paragraph holding a listed misreading becomes an error
              sample around it with listed_boost_probability)

Typo mode (mode = "typo", configs/zh/data-zh-pinyin-typo.toml)
    one store, typo: the same documents and paragraphs as the pinyin stores of the same label
    and fractions (plain documents are skipped), each paragraph a full (typo.full_share) or
    mixed sample whose keys carry one or two keyboard typos (zh_typo), the output still the
    correct text. Seeds "<key>#typo", so the pinyin samples of the same paragraphs are not
    reproduced. Layout and format as the other pinyin stores.

Slot mode (mode = "slot", configs/zh/data-zh-slot-*.toml; training-zh-newword-plan.md)
    stores plain, full, mixed, initials: the documents of the store of the same label and fractions,
    simplified only, narrowed to slot.document_share by doc_hash(label/slot, id); seeds "<key>#slot".
    A paragraph enters only if it holds a slot (zh_slot); with slot_probability up to max_slots slot words
    are replaced by lexicon draws (every occurrence, forced readings), then a plain document's paragraph is
    cut into windows and a pinyin document's paragraph gives one full / mixed / initials sample (kind_weights
    without error) whose output holds a slot occurrence. mode = "slot-count" (count()) counts slot words
    over the same documents for zh_slot.build_lexicon.

Files per store and split: {split}.tokens.bin (<u2), {split}.offsets.bin (<u8, count+1),
{split}.first.bin (u1). Every random choice comes from random.Random(doc_hash(label/rng,
id)), and parts are merged in job order, so a rebuild with the same inputs and library
versions is byte-identical.
"""
from array import array
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import importlib.metadata
import json
from pathlib import Path
import random
import shutil
import time

import numpy as np

from vimeml.posttraining.zh_pinyin import KINDS, Pinyin, encode
from vimeml.posttraining import zh_slot
from vimeml.posttraining.zh_typo import add_typos, full_pinyin
from vimeml.tokenizer.encode_zh13 import clean_paragraphs, doc_hash
from vimeml.tokenizer.zh13 import META_SPACE, sha256, write_json

FORMAT = "vimeml_zh_pinyin_v1"
STORES = ("plain",) + KINDS
TYPO_STORES = ("typo",)
SLOT_STORES = ("plain", "full", "mixed", "initials")
SLOT_KINDS = ("full", "mixed", "initials")
SPLITS = ("train", "validation")

_state = {}


def source_of(path):
    name = Path(path).name
    return "chat" if name.startswith("chat-") else "review" if name.startswith("review-") else "web"


def jobs(export, split, per_job, max_groups=0):
    import pyarrow.parquet as pq
    directory = Path(export) / split
    files = (sorted(directory.glob("web-*.parquet")) + sorted(directory.glob("review-*.parquet"))
             + [p for p in [directory / f"chat-lccc-{split}.parquet"] if p.exists()])
    out = []
    for path in files:
        groups = pq.ParquetFile(path).metadata.num_row_groups
        groups = min(groups, max_groups) if max_groups else groups
        for start in range(0, groups, per_job):
            out.append({"path": str(path), "split": split, "groups": [start, min(groups, start + per_job)],
                        "name": f"{split}-{path.stem}-{start:04d}"})
    return out


def stores_of(config):
    mode = config.get("mode")
    return TYPO_STORES if mode == "typo" else SLOT_STORES if mode in ("slot", "slot-count") else STORES


def _init(config):
    import sentencepiece as spm
    _state["config"] = config
    _state["pinyin"] = Pinyin(config["sample"], config["readings"])
    _state["sp"] = spm.SentencePieceProcessor(model_file=config["tokenizer"])
    _state["pools"] = json.loads(Path(config["pools_path"]).read_text("utf-8")) if config.get("pools_path") else None
    if config.get("mode") == "slot":
        data = json.loads(Path(config["slot"]["lexicon"]).read_text("utf-8"))
        _state["lexicon"] = zh_slot.SlotLexicon(data, "train", config["slot"]["rare_share"])
    if config.get("mode") in ("slot", "slot-count"):
        zh_slot.posseg("初始化")


class Part:
    def __init__(self, stores=STORES):
        self.stores = stores
        self.tokens = {s: array("H") for s in stores}
        self.lengths = {s: array("B") for s in stores}
        self.first = {s: array("B") for s in stores}

    def add(self, store, ids, first):
        if not (2 <= len(ids) <= 129 and 1 <= first < len(ids)):
            raise ValueError("Malformed sample")
        self.tokens[store].extend(ids)
        self.lengths[store].append(len(ids))
        self.first[store].append(first)

    def save(self, directory):
        directory.mkdir(parents=True, exist_ok=True)
        for store in self.stores:
            np.asarray(self.tokens[store], dtype="<u2").tofile(directory / f"{store}.tokens.bin")
            np.asarray(self.lengths[store], dtype="u1").tofile(directory / f"{store}.lengths.bin")
            np.asarray(self.first[store], dtype="u1").tofile(directory / f"{store}.first.bin")


def _plain(part, stats, sp, text, minimum):
    ids = [2] + sp.encode(text) + [3]
    for start in range(0, len(ids), 128):
        window = ids[start:start + 128]
        if len(window) < minimum:
            stats["plain_short_windows"] += 1
            continue
        part.add("plain", window, 1)
        stats["plain_tokens"] += len(window)


def _pinyin(part, stats, rng, text):
    config, pinyin, sp = _state["config"], _state["pinyin"], _state["sp"]
    weights = config["sample"]["kind_weights"]
    require, kind = None, None
    hit = pinyin.misread_pattern.search(text)
    if hit and rng.random() < config["listed_boost_probability"]:
        require, kind = hit.span(), "error"
    else:
        kind = rng.choices(KINDS, weights=[weights[k] for k in KINDS])[0]
    sample = pinyin.sample(rng, text, kind, require)
    if sample is None:
        stats[f"skip_{kind}"] += 1
        return
    context, keys, output, info = sample
    encoded = encode(sp, context, keys, output)
    if encoded is None:
        stats[f"skip_encode_{kind}"] += 1
        return
    ids, first, removed = encoded
    part.add(kind, ids, first)
    prefix = f"{kind}_"
    stats[prefix + "tokens"] += len(ids)
    stats[prefix + "output_chars"] += len(output)
    stats[prefix + "output_tokens"] += len(ids) - first - 1
    stats[prefix + "key_tokens"] += first - ids.index(5) - 2
    stats[prefix + "context_tokens"] += ids.index(5) - 2
    stats[prefix + "empty_context"] += ids.index(5) == 2
    stats[prefix + "apostrophes"] += "'" in keys
    stats[prefix + "context_trimmed"] += removed > 0
    for name in info.get("errors", ()):
        stats[f"error_source_{name}"] += 1
    if kind == "error":
        stats[f"error_base_{info['base']}"] += 1
        stats[f"error_count_{len(info['errors'])}"] += 1


def _typo(part, stats, rng, text):
    config, pinyin, sp = _state["config"], _state["pinyin"], _state["sp"]
    typo = config["typo"]
    base = "full" if rng.random() < typo["full_share"] else "mixed"
    sample = pinyin.sample(rng, text, base)
    if sample is None:
        stats[f"skip_{base}"] += 1
        return
    context, keys, output, info = sample
    edited = add_typos(rng, keys, info["units"], typo)
    if edited is None:
        stats["skip_typo_edit"] += 1
        return
    keys, edits = edited
    encoded = encode(sp, context, keys, output)
    if encoded is None:
        stats["skip_encode_typo"] += 1
        return
    ids, first, removed = encoded
    part.add("typo", ids, first)
    stats["typo_tokens"] += len(ids)
    stats["typo_output_chars"] += len(output)
    stats["typo_output_tokens"] += len(ids) - first - 1
    stats["typo_context_tokens"] += ids.index(5) - 2
    stats["typo_empty_context"] += ids.index(5) == 2
    stats["typo_context_trimmed"] += removed > 0
    stats[f"typo_base_{base}"] += 1
    stats[f"typo_count_{len(edits)}"] += 1
    for edit in edits:
        stats[f"typo_edit_{edit}"] += 1
    if base == "full":
        stats["typo_full_valid_pinyin" if full_pinyin(keys, pinyin.valid) else "typo_full_invalid_pinyin"] += 1


def _slot(part, stats, rng, text, plain):
    """One slot-store paragraph: tag slots, replace with slot_probability, then a plain paragraph (cut into
    windows) or one full / mixed / initials sample whose output holds a slot occurrence."""
    config, pinyin, sp, lexicon = _state["config"], _state["pinyin"], _state["sp"], _state["lexicon"]
    slot = config["slot"]
    found = zh_slot.find_slots(text, pinyin.table, lexicon.common_nouns, stats)
    for item in found:
        stats[f"slot_found_{item.cls}"] += 1
    candidates = zh_slot.groups(text, found, stats)
    if not candidates:
        stats["slot_paragraphs_without_slot"] += 1
        return
    replaced = zh_slot.replace(rng, text, candidates, lexicon, slot["max_slots"]) \
        if rng.random() < slot["slot_probability"] else None
    if replaced is None:
        new, forced, replaced_words = text, (), []
        occurrences = [(a, b, i) for i, (_, _, spans) in enumerate(candidates) for a, b in spans]
    else:
        new, forced, occurrences, replaced_words = replaced
    tag = "replaced" if replaced_words else "original"
    if plain:
        before = len(part.lengths["plain"])
        _plain(part, stats, sp, new, config["plain_minimum_tokens"])
        if len(part.lengths["plain"]) > before:
            stats[f"slot_plain_{tag}_paragraphs"] += 1
            for cls, tier, _, _ in replaced_words:
                stats[f"slot_replaced_{cls}_{tier}"] += 1
        return
    weights = config["sample"]["kind_weights"]
    kind = rng.choices(SLOT_KINDS, weights=[weights[k] for k in SLOT_KINDS])[0]
    start, end, index = rng.choice(occurrences)
    sample = pinyin.sample(rng, new, kind, (start, end), forced)
    if sample is None:
        stats[f"skip_{kind}"] += 1
        return
    context, keys, output, info = sample
    encoded = encode(sp, context, keys, output)
    if encoded is None:
        stats[f"skip_encode_{kind}"] += 1
        return
    ids, first, removed = encoded
    part.add(kind, ids, first)
    stats[f"slot_{kind}_{tag}"] += 1
    prefix = f"{kind}_"
    stats[prefix + "tokens"] += len(ids)
    stats[prefix + "output_chars"] += len(output)
    stats[prefix + "context_tokens"] += ids.index(5) - 2
    stats[prefix + "empty_context"] += ids.index(5) == 2
    stats[prefix + "context_trimmed"] += removed > 0
    for cls, tier, _, word in replaced_words:
        stats[f"slot_replaced_{cls}_{tier}"] += 1
        if word in output and word in context[removed:]:
            stats["slot_context_reuse"] += 1


def _selected(job, stats):
    """(key, u, plain_cut, paragraphs, script, repeats) for each selected document of job, in file order
    (documents at or past the pinyin cut, outside P1 or in the memorization probe are left out)."""
    import pyarrow.parquet as pq
    config, pools = _state["config"], _state["pools"]
    split, source = job["split"], source_of(job["path"])
    label = config["label"]
    if split == "train":
        plain_fraction = config["chat_plain_fraction" if source == "chat" else "web_plain_fraction"]
        pinyin_fraction = config["chat_pinyin_fraction" if source == "chat" else "web_pinyin_fraction"]
    else:
        plain_fraction = config["validation_chat_plain_fraction" if source == "chat" else "validation_plain_fraction"]
        pinyin_fraction = config["validation_chat_pinyin_fraction" if source == "chat" else "validation_pinyin_fraction"]
    repeats = config.get("chat_pinyin_repeats", 1) if split == "train" and source == "chat" else 1
    plain_cut = int(plain_fraction * 2 ** 64)
    pinyin_cut = int((plain_fraction + pinyin_fraction) * 2 ** 64)
    if pools:
        thresholds, memo_threshold = pools["thresholds"], pools["memo_threshold"]
        pool_label, memo_label = pools["labels"]["pool"], pools["labels"]["memo"]
    handle = pq.ParquetFile(job["path"])
    columns = ["text", "dialogue", "turn", "script"] if source == "chat" else ["id", "text", "script"]
    for group in range(*job["groups"]):
        table = handle.read_row_group(group, columns=columns).to_pydict()
        if source == "chat":
            keys = [f"lccc/{d}/{t}" for d, t in zip(table["dialogue"], table["turn"])]
        else:
            keys = table["id"]
        for key, text, script in zip(keys, table["text"], table["script"]):
            stats["documents_seen"] += 1
            if pools and split == "train" and source != "chat":
                h = doc_hash(pool_label, key)
                if h >= thresholds["p1"]:
                    continue
                if h < thresholds["p20"] and doc_hash(memo_label, key) < memo_threshold:
                    stats["probe_excluded"] += 1
                    continue
            u = doc_hash(label, key)
            if u >= pinyin_cut:
                continue
            if source == "chat":
                text = text.strip()
                if not text or META_SPACE in text:
                    continue
                paragraphs = [text]
            else:
                paragraphs, _ = clean_paragraphs(text)
            yield key, u, plain_cut, paragraphs, script, repeats


def _slot_selected(job, stats):
    """_selected() narrowed for slot mode and slot counting: simplified documents only, and of those a
    slot.document_share by doc_hash(label/slot, id)."""
    config = _state["config"]
    share_cut = int(config["slot"].get("document_share", 1.0) * 2 ** 64)
    for key, u, plain_cut, paragraphs, script, repeats in _selected(job, stats):
        if script != "hans":
            stats["slot_skipped_hant_documents"] += 1
            continue
        if doc_hash(config["label"] + "/slot", key) >= share_cut:
            continue
        yield key, u, plain_cut, paragraphs


def run_job(job):
    config, sp = _state["config"], _state["sp"]
    label, mode = config["label"], config.get("mode")
    source = source_of(job["path"])
    part, stats = Part(stores_of(config)), Counter()
    if mode == "slot":
        for key, u, plain_cut, paragraphs in _slot_selected(job, stats):
            plain = u < plain_cut
            stats["slot_plain_documents" if plain else "slot_pinyin_documents"] += 1
            rng = random.Random(doc_hash(label + "/rng", f"{key}#slot"))
            for paragraph in paragraphs:
                _slot(part, stats, rng, paragraph, plain)
        part.save(Path(config["parts_dir"]) / job["name"])
        return job["name"], source, {s: len(part.lengths[s]) for s in part.stores}, dict(stats)
    for key, u, plain_cut, paragraphs, script, repeats in _selected(job, stats):
        if mode == "typo":
            if u < plain_cut:
                continue
            if script != "hans":
                stats["pinyin_skipped_hant_documents"] += 1
                continue
            stats["pinyin_documents"] += 1
            rng = random.Random(doc_hash(label + "/rng", f"{key}#typo"))
            for paragraph in paragraphs:
                stats["pinyin_paragraphs"] += 1
                _typo(part, stats, rng, paragraph)
            continue
        rng = random.Random(doc_hash(label + "/rng", key))
        if u < plain_cut:
            stats["plain_documents"] += 1
            for paragraph in paragraphs:
                _plain(part, stats, sp, paragraph, config["plain_minimum_tokens"])
        elif script == "hans":
            stats["pinyin_documents"] += 1
            for paragraph in paragraphs:
                stats["pinyin_paragraphs"] += 1
                _pinyin(part, stats, rng, paragraph)
            # chat_pinyin_repeats > 1 draws extra samples per train utterance, each from its own seed
            for r in range(1, repeats):
                extra = random.Random(doc_hash(label + "/rng", f"{key}#{r}"))
                for paragraph in paragraphs:
                    stats["pinyin_repeat_paragraphs"] += 1
                    _pinyin(part, stats, extra, paragraph)
        else:
            stats["pinyin_skipped_hant_documents"] += 1
    part.save(Path(config["parts_dir"]) / job["name"])
    counts = {s: len(part.lengths[s]) for s in part.stores}
    return job["name"], source, counts, dict(stats)


def count_job(job):
    """Slot-word counts {(class, word): n} over the documents slot mode reads (classes of zh_slot.FLAGS,
    n words as "N"), with no alignment check: the counts feed zh_slot.build_lexicon."""
    stats, counts = Counter(), Counter()
    for _, _, _, paragraphs in _slot_selected(job, stats):
        stats["slot_documents"] += 1
        for paragraph in paragraphs:
            stats["slot_paragraphs"] += 1
            for start, end, word, flag in zh_slot.posseg(paragraph):
                cls = zh_slot.FLAGS.get(flag)
                if cls and zh_slot.MIN_LENGTH <= end - start <= zh_slot.MAX_LENGTH and zh_slot.HAN.fullmatch(word):
                    counts[cls, word] += 1
    return job["name"], dict(stats), counts


def merge(parts_dir, names, output_dir, split, stores=STORES):
    result = {}
    for store in stores:
        directory = Path(output_dir) / store
        directory.mkdir(parents=True, exist_ok=True)
        lengths = [np.fromfile(Path(parts_dir) / n / f"{store}.lengths.bin", dtype="u1") for n in names]
        lengths = np.concatenate(lengths).astype("<u8") if lengths else np.zeros(0, "<u8")
        offsets = np.zeros(len(lengths) + 1, dtype="<u8")
        np.cumsum(lengths, out=offsets[1:])
        with open(directory / f"{split}.tokens.bin", "wb") as out:
            for n in names:
                out.write((Path(parts_dir) / n / f"{store}.tokens.bin").read_bytes())
        with open(directory / f"{split}.first.bin", "wb") as out:
            for n in names:
                out.write((Path(parts_dir) / n / f"{store}.first.bin").read_bytes())
        offsets.tofile(directory / f"{split}.offsets.bin")
        if (directory / f"{split}.tokens.bin").stat().st_size != 2 * int(offsets[-1]):
            raise ValueError(f"{store}/{split} token size mismatch")
        result[store] = {"examples": int(len(lengths)), "tokens": int(offsets[-1]),
                         "files": {f"{split}.{k}.bin": sha256(directory / f"{split}.{k}.bin")
                                   for k in ("tokens", "offsets", "first")}}
    return result


def preview(output_dir, sp, count=40, stores=STORES):
    lines = []
    for store in stores:
        directory = Path(output_dir) / store
        ids = np.fromfile(directory / "validation.tokens.bin", dtype="<u2")
        offsets = np.fromfile(directory / "validation.offsets.bin", dtype="<u8")
        first = np.fromfile(directory / "validation.first.bin", dtype="u1")
        for i in range(min(count, len(first))):
            seq = ids[offsets[i]:offsets[i + 1]].tolist()
            if store == "plain":
                lines.append({"store": store, "text": sp.decode(seq)})
                continue
            r, o = seq.index(5), seq.index(6)
            lines.append({"store": store, "context": sp.decode(seq[2:r]), "keys": sp.decode(seq[r + 1:o]),
                          "output": sp.decode(seq[int(first[i]):-1])})
    with open(Path(output_dir) / "preview.jsonl", "w", encoding="utf-8", newline="\n") as out:
        for line in lines:
            out.write(json.dumps(line, ensure_ascii=False) + "\n")


def build(config, export, output_dir, identity, max_groups=0):
    import sentencepiece as spm
    started = time.time()
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"{output_dir} exists; remove it first")
    if sha256(config["tokenizer"]) != config["tokenizer_sha256"]:
        raise ValueError("tokenizer identity mismatch")
    if config.get("pools_path"):
        pools = json.loads(Path(config["pools_path"]).read_text("utf-8"))
        if pools["status"] != "complete" or (identity.get("frozen") and
                                              pools["export"]["manifest_sha256"] != identity["manifest_sha256"]):
            raise ValueError("pools.json does not match the export")
    if sha256(config["readings"]) != config["readings_sha256"]:
        raise ValueError("reading table identity mismatch")
    slot = config.get("mode") == "slot"
    if slot and sha256(config["slot"]["lexicon"]) != config["slot"]["lexicon_sha256"]:
        raise ValueError("slot lexicon identity mismatch")
    config = dict(config, parts_dir=str(output_dir / "parts"))
    manifest = {"format": FORMAT, "status": "partial", "stores": {}, "stats": {}}
    with ProcessPoolExecutor(config["workers"], initializer=_init, initargs=(config,)) as pool:
        for split in SPLITS:
            todo = jobs(export, split, config["row_groups_per_job"], max_groups)
            names, stats, sources = [], Counter(), {}
            for done, (name, source, counts, part_stats) in enumerate(pool.map(run_job, todo), 1):
                names.append(name)
                stats.update(part_stats)
                for store, n in counts.items():
                    sources.setdefault(store, Counter())[source] += n
                if done % 20 == 0 or done == len(todo):
                    print(f"{split} {done}/{len(todo)} jobs {time.time() - started:.0f}s", flush=True)
            manifest["stores"][split] = merge(config["parts_dir"], names, output_dir, split, stores_of(config))
            for store in stores_of(config):
                manifest["stores"][split][store]["sources"] = dict(sources.get(store, {}))
            manifest["stats"][split] = dict(sorted(stats.items()))
    shutil.rmtree(config["parts_dir"])
    sp = spm.SentencePieceProcessor(model_file=config["tokenizer"])
    preview(output_dir, sp, stores=stores_of(config))
    here = Path(__file__).resolve().parent
    manifest.update({
        "status": "complete",
        "export": identity,
        "pools_sha256": sha256(config["pools_path"]) if config.get("pools_path") else None,
        "tokenizer_sha256": config["tokenizer_sha256"],
        "config": {k: v for k, v in config.items() if k not in ("parts_dir",)},
        "max_row_groups": max_groups,
        "code_sha256": {name: sha256(here / name) for name in ("zh_pinyin.py", "zh_pinyin_data.py", "zh_typo.py")
                        + (("zh_slot.py", "zh_readings.py") if slot else ())},
        "readings_sha256": config["readings_sha256"],
        "libraries": {"sentencepiece": importlib.metadata.version("sentencepiece"),
                      **({"jieba": zh_slot.jieba_version()} if slot else {})},
    })
    write_json(output_dir / "manifest.json", manifest)
    write_json(output_dir / "run.json", {"seconds": round(time.time() - started, 1)})
    return manifest


def count(config, export, max_groups=0):
    """Merged count_job() over the train split: (Counter{(class, word): n}, stats)."""
    config = dict(config, mode="slot-count")
    counts, stats = Counter(), Counter()
    started = time.time()
    with ProcessPoolExecutor(config["workers"], initializer=_init, initargs=(config,)) as pool:
        todo = jobs(export, "train", config["row_groups_per_job"], max_groups)
        for done, (_, part_stats, part_counts) in enumerate(pool.map(count_job, todo), 1):
            counts.update(part_counts)
            stats.update(part_stats)
            if done % 20 == 0 or done == len(todo):
                print(f"count {done}/{len(todo)} jobs {time.time() - started:.0f}s", flush=True)
    return counts, dict(sorted(stats.items()))
