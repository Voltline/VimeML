"""Simulated user lexicons for vime_sim.py --userdb, built from a records file's word segmentation.

    python -X utf8 scripts/zh/vime_sim/lexicon_sets.py RECORDS.jsonl OUT_DIR [--rime-home ~/vimerime]

Writes Rime user dictionary texts (phrase<TAB>syllables<TAB>1, as Vime imports a cell dictionary):
- hit.txt:   target words (2+ hanzi) that Rime alone does not put first for their own spelling,
             the words a user lexicon exists for;
- noise.txt: for every target word, the best Rime homophone of the same length that is not the target
             and not already Rime's first choice, a lexicon of plausible but wrong words;
- mix.txt:   both.
Also writes stats.json (counts only).
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rime_client import RimeClient  # noqa: E402
from vime_sim import is_ideographic, wsl_path  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("records")
    ap.add_argument("out")
    ap.add_argument("--rime-home", default="~/vimerime")
    args = ap.parse_args()
    server = Path(__file__).resolve().parent / "rime_server.py"
    shell = f"cd {args.rime_home} && python3 {wsl_path(server) if os.name == 'nt' else server} " \
            "build/libvimerime.so RimeData"
    rime = RimeClient(["wsl", "-e", "bash", "-lc", shell] if os.name == "nt" else ["bash", "-lc", shell])

    words = {}
    for line in open(args.records, encoding="utf-8"):
        if line.strip():
            for w in json.loads(line)["words"]:
                text = w["text"]
                if len(text) >= 2 and all(map(is_ideographic, text)):
                    words.setdefault((text, " ".join(w["pinyin"])), w["full_input"])
    items = sorted(words.items())
    replies = rime.lookups([full for _, full in items], 12)
    rime.close()
    hit, noise = [], []
    for ((text, pinyin), _), r in zip(items, replies):
        same = [c["genuine"] for c in r["candidates"]
                if c["covers"] and len(c["genuine"]) == len(text) and all(map(is_ideographic, c["genuine"]))]
        first = same[0] if same else None
        if first != text:
            hit.append((text, pinyin))
        other = next((x for x in same if x != text and x != first), None)
        if other is not None:
            noise.append((other, pinyin))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("hit", hit), ("noise", noise), ("mix", hit + noise)):
        with open(out / f"{name}.txt", "w", encoding="utf-8", newline="\n") as f:
            f.writelines(f"{t}\t{p}\t1\n" for t, p in dict.fromkeys(rows))
    stats = {"target_words": len(items), "hit": len(set(hit)), "noise": len(set(noise))}
    (out / "stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    print(stats)


if __name__ == "__main__":
    main()
