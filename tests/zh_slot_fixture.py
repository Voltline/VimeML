"""A tiny Rime-style reading table and a fake export for the slot-mode tests (no corpus, no real dictionary)."""
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOKENIZER = ROOT / "artifacts/tokenizers/zh-v13/zh-unigram-12288/tokenizer.model"

CHARS = {
    "我": "wo", "们": "men", "今": "jin", "天": "tian", "在": "zai", "北": "bei", "京": "jing", "见": "jian",
    "到": "dao", "了": "le", "张": "zhang", "伟": "wei", "老": "lao", "师": "shi", "他": "ta", "说": "shuo",
    "明": "ming", "去": "qu", "上": "shang", "海": "hai", "的": "de", "公": "gong", "司": "si", "很": "hen",
    "大": "da", "是": "shi", "一": "yi", "个": "ge", "好": "hao", "人": "ren", "学": "xue", "校": "xiao",
    "生": "sheng", "小": "xiao", "王": "wang", "李": "li", "华": "hua", "来": "lai", "和": "he", "朋": "peng",
    "友": "you", "吃": "chi", "饭": "fan", "中": "zhong", "国": "guo", "有": "you", "年": "nian", "会": "hui",
    "开": "kai", "总": "zong", "晓": "xiao", "红": "hong", "杭": "hang", "州": "zhou", "银": "yin", "科": "ke",
    "技": "ji", "软": "ruan", "件": "jian", "东": "dong", "方": "fang", "刘": "liu", "芳": "fang", "丽": "li",
    "平": "ping", "安": "an", "静": "jing", "陈": "chen", "敏": "min", "西": "xi", "湖": "hu", "边": "bian",
    "散": "san", "步": "bu", "也": "ye", "喜": "xi", "欢": "huan", "这": "zhe", "家": "jia", "单": "dan", "色": "se", "演": "yan",
}
# Polyphones: (char, reading, weight); 行 is ambiguous (hang/xing), 长 too, 单 reads dan unless a surname.
POLY = [("行", "xing", 60), ("行", "hang", 40), ("长", "chang", 70), ("长", "zhang", 30), ("单", "shan", 5),
        ("角", "jiao", 60), ("角", "jue", 40)]
WORDS = {
    "我们": ("wo men", 1000), "今天": ("jin tian", 800), "北京": ("bei jing", 500), "见到": ("jian dao", 300),
    "老师": ("lao shi", 400), "张伟": ("zhang wei", 50), "明天": ("ming tian", 600), "上海": ("shang hai", 500),
    "公司": ("gong si", 600), "学校": ("xue xiao", 400), "学生": ("xue sheng", 400), "朋友": ("peng you", 500),
    "吃饭": ("chi fan", 300), "中国": ("zhong guo", 900), "银行": ("yin hang", 300), "科技": ("ke ji", 300),
    "软件": ("ruan jian", 200), "杭州": ("hang zhou", 200), "一个": ("yi ge", 900), "开会": ("kai hui", 200),
    "东方": ("dong fang", 100), "西湖": ("xi hu", 200), "散步": ("san bu", 150), "喜欢": ("xi huan", 600),
    "这家": ("zhe jia", 300), "很大": ("hen da", 100), "好人": ("hao ren", 100), "陈敏": ("chen min", 20),
    "角色": ("jue se", 300),
}


def dictionary_text():
    lines = ["# tiny test dictionary", "---", "name: vime_pinyin", "...", ""]
    for char, reading in CHARS.items():
        lines.append(f"{char}\t{reading}\t100")
    for char, reading, weight in POLY:
        lines.append(f"{char}\t{reading}\t{weight}")
    for word, (reading, weight) in WORDS.items():
        lines.append(f"{word}\t{reading}\t{weight}")
    return "\n".join(lines) + "\n"


def write_dictionary(path):
    Path(path).write_text(dictionary_text(), encoding="utf-8", newline="\n")
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


TEMPLATES = [
    "我们今天在北京见到了张伟老师。张伟说明天去上海。",
    "他是一个好人，也喜欢在西湖边散步。",
    "陈敏在杭州的一个科技公司开会，陈敏很喜欢这家公司。",
    "王晓红和朋友在上海吃饭。",
    "中国银行的软件很大。我们明天去北京。",
    "李华是学校的学生，李华喜欢和朋友去西湖边散步。",
    "刘芳今天在杭州见到了陈敏。",
    "张伟演一个老师的角色。",
    "東方的老師",  # traditional, skipped by pinyin and slot samples
]


def documents(count=48):
    out = []
    for i in range(count):
        a, b = TEMPLATES[i % len(TEMPLATES)], TEMPLATES[(i * 3 + 1) % len(TEMPLATES)]
        text = a + "\n" + b if i % 2 else a
        script = "hant" if "東" in text else "hans"
        out.append((f"doc{i:03d}", text, script))
    return out


def write_export(directory, count=48):
    import pyarrow as pa
    import pyarrow.parquet as pq
    directory = Path(directory)
    for split, n in (("train", count), ("validation", count // 3)):
        (directory / split).mkdir(parents=True, exist_ok=True)
        docs = documents(n)
        table = pa.table({"id": [d[0] + split[0] for d in docs], "text": [d[1] for d in docs],
                          "script": [d[2] for d in docs]})
        pq.write_table(table, directory / split / "web-00000.parquet", row_group_size=8)


def config(tmp, readings_sha, **extra):
    import hashlib as h
    sample = {"kind_weights": {"full": 15, "mixed": 15, "initials": 15, "error": 5},
              "target_lengths": [[2, 4, 15], [5, 10, 40], [11, 20, 35], [21, 30, 10]],
              "empty_context_probability": 0.10, "max_context_characters": 96, "apostrophe_probability": 0.3,
              "keep_zh_probability": 0.15, "mixed_abbreviation_range": [0.3, 0.7], "error_full_share": 0.6,
              "error_listed_probability": 0.9, "error_single_probability": 0.75, "error_polyphone_share": 0.7,
              "common_reading_share": 0.05}
    out = {"tokenizer": str(TOKENIZER), "tokenizer_sha256": h.sha256(TOKENIZER.read_bytes()).hexdigest(),
           "readings": str(Path(tmp) / "dict.yaml"), "readings_sha256": readings_sha, "label": "zh-slot-test",
           "context_length": 128, "workers": 1, "row_groups_per_job": 2,
           "web_plain_fraction": 0.3, "web_pinyin_fraction": 0.7, "chat_plain_fraction": 0,
           "chat_pinyin_fraction": 0, "validation_plain_fraction": 0.3, "validation_pinyin_fraction": 0.7,
           "validation_chat_plain_fraction": 0, "validation_chat_pinyin_fraction": 0,
           "plain_minimum_tokens": 4, "listed_boost_probability": 0.5, "sample": sample}
    out.update(extra)
    return out
