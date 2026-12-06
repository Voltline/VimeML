"""Slot replacement for the zh new-word augmentation (docs/zh-CN/zh/training/training-zh-newword-plan.md).

Slots
    jieba part-of-speech tags mark four classes: PER (nr, nrfg, nrt), LOC (ns), ORG (nt), TERM (nz, and
    n below f_rare in the counted training corpora). A slot holds 2-6 Han characters and both its ends
    fall on the Rime segmentation bounds of its Han run (ReadingTable.segment), so replacing it leaves
    the readings of the rest of the paragraph as they were. A slot word is replaced only if every one of
    its occurrences in the paragraph is a slot of one class; all occurrences then get the same new word.

Lexicon (build_lexicon, from counts of slot words over the slot stores' training documents)
    LOC / ORG / TERM: corpus slot words with at least min_count occurrences, split into common
    (>= f_rare) and rare; readings from the Rime dictionary's heaviest reading, otherwise each
    character's only reading holding >= common_reading_share of its weight (a word with an
    ambiguous character is dropped). PER: synthetic names, a surname (fixed readings for polyphonic
    surnames) and one or two given-name characters counted in the corpus PER words, or a form 小X,
    老X, X总. 10% of corpus words (by doc_hash(EVAL_LABEL, word)) and a separately seeded list of names
    (none counted as a corpus PER word, none a dictionary word) are held out for evaluation; training
    draws never return them.
"""
import importlib.metadata
import random
import re
from collections import Counter
from typing import NamedTuple

from vimeml.posttraining.zh_pinyin import HAN_RUN
from vimeml.tokenizer.encode_zh13 import doc_hash

LEXICON_FORMAT = "vimeml_zh_slot_lexicon_v1"
CLASSES = ("PER", "LOC", "ORG", "TERM")
FLAGS = {"nr": "PER", "nrfg": "PER", "nrt": "PER", "ns": "LOC", "nt": "ORG", "nz": "TERM", "n": "N"}
HAN = re.compile(r"[一-鿿]+")
MIN_LENGTH, MAX_LENGTH = 2, 6
EVAL_LABEL = "zh-slot-eval"
EVAL_SHARE = 0.10

# Common surnames, most frequent first (weights fall as 1 / (rank + 10)).
SURNAMES = ("王李张刘陈杨黄赵吴周徐孙马朱胡郭何林罗高郑梁谢宋唐许韩冯邓曹彭曾肖田董袁潘蒋蔡余杜叶程魏苏吕丁任"
            "沈姚卢傅钟姜崔谭廖范汪陆金石戴贾韦夏邱方侯邹熊孟秦白毛江闫薛尹付段雷黎史龙钱贺陶顾龚郝邵万覃武"
            "严洪赖莫孔汤向常温康施文牛樊葛邢安齐易乔伍庞颜倪庄聂章鲁岳翟殷詹申欧耿关兰焦俞左柳甘祝包宁尚符"
            "舒阮柯纪梅童凌毕单季裴霍涂成苗谷盛曲翁冉骆蓝路游辛靳管柴蒙鲍华喻祁蒲房滕屈饶解牟艾尤阳时穆农司"
            "卓古吉缪简车项连芦麦褚娄窦戚岑景党宫费卜冷晏席卫米柏宗瞿桂全佟应臧闵苟邬边卞姬师和仇栾隋商刁沙"
            "荣巫寇桑郎甄丛仲虞敖巩明佘池查麻苑迟邝")
COMPOUND_SURNAMES = ("欧阳", "司马", "上官", "诸葛", "东方", "皇甫", "令狐", "慕容", "夏侯", "公孙", "尉迟",
                     "长孙", "宇文", "司徒", "端木", "独孤", "南宫", "西门")
COMPOUND_WEIGHT = 0.002
# Polyphonic surnames read as surnames; every other surname must have a single common reading.
SURNAME_READINGS = {
    "单": "shan", "曾": "zeng", "仇": "qiu", "区": "ou", "解": "xie", "朴": "piao", "查": "zha", "盖": "ge",
    "覃": "qin", "缪": "miao", "翟": "zhai", "乐": "yue", "柏": "bai", "种": "chong", "秘": "bi", "车": "che",
    "宁": "ning", "召": "shao", "华": "hua", "任": "ren", "沈": "shen", "石": "shi", "曲": "qu", "长": "zhang",
    "尉迟": "yu chi", "长孙": "zhang sun", "万俟": "mo qi",
}
TITLES = (("小", "xiao", True), ("老", "lao", True), ("总", "zong", False))
# Never given-name characters, however often jieba's PER tags put them after a surname (pronouns,
# particles, function words, kinship and title words).
GIVEN_STOP = frozenset("你您我他她它们的了着过是在不也都就还和与跟同及或吗呢吧啊呀么嘛哦哈呵嗯哎唉这那哪谁啥怎"
                       "个些几每各某该其此之乎者矣焉哉一二两三四五六七八九十百千万亿零"
                       "爸妈爷奶姐哥弟妹叔姨舅婶嫂伯姑公婆儿女孙先总师长官员主任经理老板少")


class Slot(NamedTuple):
    start: int
    end: int
    word: str
    cls: str


_posseg = []


def jieba_version():
    return importlib.metadata.version("jieba")


def posseg(text):
    """[(start, end, word, flag)] from jieba.posseg (HMM on), or [] if the pieces do not rebuild text."""
    if not _posseg:
        import jieba
        import jieba.posseg
        jieba.setLogLevel(60)
        jieba.initialize()
        _posseg.append(jieba.posseg)
    out, i = [], 0
    for pair in _posseg[0].cut(text):
        out.append((i, i + len(pair.word), pair.word, pair.flag))
        i += len(pair.word)
    return out if i == len(text) and "".join(w for _, _, w, _ in out) == text else []


def _count(stats, key):
    if stats is not None:
        stats[key] += 1


def find_slots(text, table, common_nouns=None, stats=None):
    """Slots of text aligned to the Rime segmentation; skips counted in stats by reason.

    common_nouns None: n words come back as class "N"; otherwise an n word is a TERM slot unless it is in
    common_nouns (count >= f_rare)."""
    runs = [(m.start(), m.end()) for m in HAN_RUN.finditer(text)]
    bounds, out = {}, []
    for start, end, word, flag in posseg(text):
        cls = FLAGS.get(flag)
        if cls is None:
            continue
        if cls == "N" and common_nouns is not None:
            if word in common_nouns:
                continue
            cls = "TERM"
        if not (MIN_LENGTH <= end - start <= MAX_LENGTH) or not HAN.fullmatch(word):
            _count(stats, "slot_skip_length")
            continue
        run = next(r for r in runs if r[0] <= start and end <= r[1])
        if run not in bounds:
            segments = table.segment(text[run[0]:run[1]])
            bounds[run] = None if segments is None else {run[0]} | {run[0] + b for _, b, _ in segments}
        if bounds[run] is None:
            _count(stats, "slot_skip_untypeable")
            continue
        if start not in bounds[run] or end not in bounds[run]:
            _count(stats, "slot_skip_boundary")
            continue
        out.append(Slot(start, end, word, cls))
    return out


def groups(text, slots, stats=None):
    """[(word, cls, [(start, end), ...])] in first-occurrence order: the slot words whose every occurrence
    in text is a slot of a single class."""
    by = {}
    for slot in slots:
        by.setdefault(slot.word, []).append(slot)
    out = []
    for word, items in by.items():
        if len({s.cls for s in items}) != 1 or text.count(word) != len(items):
            _count(stats, "slot_skip_inconsistent")
            continue
        out.append((word, items[0].cls, [(s.start, s.end) for s in items]))
    return out


def is_eval(word):
    return doc_hash(EVAL_LABEL, word) < int(EVAL_SHARE * 2 ** 64)


def word_reading(table, word, share):
    """Syllables of word: the dictionary's heaviest reading, else each character's only common reading;
    None if a character is outside the dictionary or has more than one common reading."""
    if not HAN.fullmatch(word) or any(c not in table.words for c in word):
        return None
    if word in table.best:
        return list(table.best[word][0])
    out = []
    for char in word:
        common = table.common(char, share)
        if len(common) > 1:
            return None
        reading = common[0] if common else table.default(char)
        if reading is None:
            return None
        out.append(reading)
    return out


class NameMaker:
    """Synthetic names: surname + 1-2 given characters, or 小X / 老X / X总 with title_share."""

    def __init__(self, surnames, given, title_share, single_given_share, exclude=()):
        self.surnames = [(s, r.split() if isinstance(r, str) else list(r)) for s, r, _ in surnames]
        self.given = [(c, r) for c, r, _ in given]
        self.surname_cum, self.given_cum, total = [], [], 0.0
        for _, _, w in surnames:
            total += w
            self.surname_cum.append(total)
        total = 0.0
        for _, _, w in given:
            total += w
            self.given_cum.append(total)
        self.title_share, self.single_given_share = title_share, single_given_share
        self.exclude = frozenset(exclude)

    def make(self, rng):
        for _ in range(20):
            surname, reading = rng.choices(self.surnames, cum_weights=self.surname_cum)[0]
            if len(surname) == 1 and rng.random() < self.title_share:
                title, title_reading, before = rng.choice(TITLES)
                name = title + surname if before else surname + title
                syllables = [title_reading] + reading if before else reading + [title_reading]
            else:
                picked = rng.choices(self.given, cum_weights=self.given_cum,
                                     k=1 if rng.random() < self.single_given_share else 2)
                name = surname + "".join(c for c, _ in picked)
                syllables = reading + [r for _, r in picked]
            if name not in self.exclude:
                return name, syllables
        return None


def surname_table(table, share):
    """[(surname, reading, weight)] for the surnames with a certain reading."""
    out = []
    for rank, surname in enumerate(SURNAMES):
        reading = SURNAME_READINGS.get(surname)
        if reading is None:
            common = table.common(surname, share)
            reading = common[0] if len(common) == 1 else None
        if reading and all(s in table.syllables for s in reading.split()):
            out.append((surname, reading, 1.0 / (rank + 10)))
    single = sum(w for _, _, w in out)
    for surname in COMPOUND_SURNAMES:
        reading = SURNAME_READINGS.get(surname) or " ".join(word_reading(table, surname, share) or [])
        if reading and len(reading.split()) == 2:
            out.append((surname, reading, single * COMPOUND_WEIGHT))
    return out


def build_lexicon(counts, table, settings):
    """Lexicon dict from Counter{(class, word): count} (class in FLAGS values) and settings:
    f_rare, min_count, common_reading_share, title_share, single_given_share, given_min_count,
    given_max, eval_names, name_seed."""
    share, f_rare, min_count = settings["common_reading_share"], settings["f_rare"], settings["min_count"]
    stats = Counter()
    classes = {c: {"common": {}, "rare": {}, "eval": {}} for c in CLASSES if c != "PER"}
    common_nouns = sorted(w for (c, w), n in counts.items() if c == "N" and n >= f_rare)
    per = Counter()
    for (cls, word), n in sorted(counts.items()):
        if cls == "PER":
            per[word] += n
            continue
        if cls == "N" and n >= f_rare:
            continue
        target = "TERM" if cls == "N" else cls
        if n < min_count:
            stats[f"skip_min_count_{target}"] += 1
            continue
        reading = word_reading(table, word, share)
        if reading is None:
            stats[f"skip_reading_{target}"] += 1
            continue
        tier = "common" if n >= f_rare else "rare"
        place = classes[target]["eval" if is_eval(word) else tier]
        if word not in place:
            place[word] = [word, " ".join(reading)] + ([tier] if is_eval(word) else [])
    surnames = surname_table(table, share)
    singles = {s for s, _, _ in surnames if len(s) == 1}
    compounds = {s for s, _, _ in surnames if len(s) == 2}
    given = Counter()
    for word, n in per.items():
        rest = word[2:] if word[:2] in compounds else word[1:] if word[0] in singles else ""
        if 1 <= len(rest) <= 2:
            for char in rest:
                given[char] += n
    names = []
    for char, n in sorted(given.items(), key=lambda x: (-x[1], x[0])):
        if n < settings["given_min_count"] or len(names) >= settings["given_max"]:
            continue
        common = table.common(char, share)
        if char not in GIVEN_STOP and len(common) == 1 and common[0] in table.syllables:
            names.append((char, common[0], n))
    eval_names, held = [], set()
    if names:
        maker = NameMaker(surnames, names, settings["title_share"], settings["single_given_share"])
        rng = random.Random(settings["name_seed"])
        for _ in range(settings["eval_names"] * 50):
            if len(eval_names) >= settings["eval_names"]:
                break
            made = maker.make(rng)
            if made and made[0] not in per and made[0] not in table.words and made[0] not in held:
                held.add(made[0])
                eval_names.append([made[0], " ".join(made[1])])
    stats["eval_names"] = len(eval_names)
    for cls, tiers in classes.items():
        for tier, words in tiers.items():
            stats[f"{cls}_{tier}"] = len(words)
    return {
        "format": LEXICON_FORMAT, "settings": dict(settings), "jieba": jieba_version(),
        "classes": {c: {t: list(v.values()) for t, v in tiers.items()} for c, tiers in classes.items()},
        "names": {"surnames": [[s, r, w] for s, r, w in surnames], "given": [list(x) for x in names],
                  "eval": eval_names},
        "common_nouns": common_nouns, "stats": dict(sorted(stats.items())),
    }


class SlotLexicon:
    """draw(rng, cls, avoid) -> (word, syllables, tier) or None, from the training or the evaluation part."""

    def __init__(self, data, split="train", rare_share=0.7, eval_tiers=("common", "rare")):
        if data.get("format") != LEXICON_FORMAT:
            raise ValueError("not a slot lexicon")
        if split not in ("train", "eval"):
            raise ValueError(split)
        settings = data["settings"]
        self.split, self.rare_share = split, rare_share
        self.common_nouns = frozenset(data["common_nouns"])
        self.eval_names = [(n, r.split()) for n, r in data["names"]["eval"]]
        if split == "train":
            self.words = {c: {t: [(w, r.split()) for w, r in v[t]] for t in ("common", "rare")}
                          for c, v in data["classes"].items()}
            self.names = NameMaker(data["names"]["surnames"], data["names"]["given"], settings["title_share"],
                                   settings["single_given_share"], exclude={n for n, _ in self.eval_names})
        else:
            self.words = {c: [(w, r.split(), t) for w, r, t in v["eval"] if t in eval_tiers]
                          for c, v in data["classes"].items()}

    def draw(self, rng, cls, avoid=()):
        for _ in range(10):
            if cls == "PER":
                if self.split == "train":
                    made = self.names.make(rng) if self.names.given else None
                    got = None if made is None else (made[0], made[1], "synthetic")
                else:
                    got = (*rng.choice(self.eval_names), "eval") if self.eval_names else None
            elif self.split == "train":
                pools = self.words.get(cls, {})
                tier = "rare" if rng.random() < self.rare_share else "common"
                if not pools.get(tier):
                    tier = "common" if tier == "rare" else "rare"
                if not pools.get(tier):
                    return None
                word, syllables = rng.choice(pools[tier])
                got = (word, syllables, tier)
            else:
                pool = self.words.get(cls)
                got = rng.choice(pool) if pool else None
            if got is None:
                return None
            if got[0] not in avoid:
                return got
        return None


def replace(rng, text, candidates, lexicon, max_slots=2):
    """Replace up to max_slots slot words of groups() output, every occurrence of each, by lexicon draws.

    Returns (new text, forced [(start, end, syllables)], occurrences [(start, end, group index)],
    replaced [(cls, tier, old word, new word)]) in new-text coordinates, or None if nothing was drawn."""
    chosen = sorted(rng.sample(range(len(candidates)), min(max_slots, len(candidates))))
    picks, used = {}, set()
    for i in chosen:
        word, cls, _ = candidates[i]
        # a new word must not occur in the paragraph already, nor contain the old word
        fits = lambda x: x[0] not in text and word not in x[0]  # noqa: E731
        for _ in range(5):
            got = lexicon.draw(rng, cls, avoid={word} | used)
            if got is None or fits(got):
                break
        if got is not None and fits(got):
            picks[i] = got
            used.add(got[0])
    if not picks:
        return None
    edits = sorted((a, b, i) for i in picks for a, b in candidates[i][2])
    pieces, forced, occurrences, shift, last = [], [], [], 0, 0
    for a, b, i in edits:
        new, syllables, _ = picks[i]
        pieces.append(text[last:a])
        pieces.append(new)
        start = a + shift
        forced.append((start, start + len(new), list(syllables)))
        occurrences.append((start, start + len(new), i))
        shift += len(new) - (b - a)
        last = b
    pieces.append(text[last:])
    replaced = [(candidates[i][1], picks[i][2], candidates[i][0], picks[i][0]) for i in sorted(picks)]
    return "".join(pieces), forced, occurrences, replaced
