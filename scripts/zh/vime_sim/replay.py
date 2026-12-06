"""Replay the pause decisions of a vime_sim.py run (traces.jsonl) under other Tunings, in seconds.

    python -X utf8 scripts/zh/vime_sim/replay.py RUN_DIR/traces.jsonl \
        --variant tokenBonus=0.5 --variant rescoreWeight=1.2,tokenBonus=0.3 [--race generation]
    python -X utf8 scripts/zh/vime_sim/replay.py RUN_DIR/traces.jsonl --grid tokenBonus=-1:1:0.25

Each variant is compared with the default Tuning (or --base) case by case: top-1 / top-3 rates per input
group and paired top-1 wins/losses with an exact two-sided sign test, over cases and over sentences
(net top-1 change summed over a sentence's inputs, since its abbreviations are not independent). Only Tuning fields read by the pause
decision change anything (rescoreWeight, unified, unifiedFullSyllables, rimePool up to 4, tokenBonus,
leadMargin, toleranceGuard, secondaryMargin, generation); per-key ranking is fixed by the recorded run.
"""
import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vime_sim import Tuning, finish, set_lexicon  # noqa: E402


def sign_p(wins, losses):
    n, k = wins + losses, min(wins, losses)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def evaluate(rows, tuning, race):
    out = []
    for r in rows:
        shown = finish(r["trace"], tuning, race).shown
        rank = next((k + 1 for k, x in enumerate(shown) if x == r["target"]), None)
        out.append(rank)
    return out


def grid(spec):
    name, rng = spec.split("=", 1)
    lo, hi, step = map(float, rng.split(":"))
    n = int(round((hi - lo) / step))
    return [f"{name}={lo + i * step:g}" for i in range(n + 1)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("traces")
    ap.add_argument("--variant", action="append", default=[])
    ap.add_argument("--grid", action="append", default=[], help="NAME=LO:HI:STEP")
    ap.add_argument("--base", default="", help="Tuning the variants are compared with")
    ap.add_argument("--race", choices=("correction", "generation"), default="generation")
    ap.add_argument("--kinds", default="", help="comma list of kinds to keep (full, abbr0, ...)")
    ap.add_argument("--json", help="write all results here")
    ap.add_argument("--lexicon", help="user dictionary text whose phrases Tuning.lexiconBonus counts")
    args = ap.parse_args()

    if args.lexicon:
        set_lexicon(line.split("	")[0] for line in open(args.lexicon, encoding="utf-8")
                    if line.strip() and not line.startswith("#"))
    rows = [json.loads(line) for line in open(args.traces, encoding="utf-8") if line.strip()]
    if args.kinds:
        keep = set(args.kinds.split(","))
        rows = [r for r in rows if r["kind"] in keep]
    groups = ["full" if r["kind"] == "full" else "abbr" for r in rows]
    variants = list(args.variant)
    for g in args.grid:
        variants += grid(g)
    base = evaluate(rows, Tuning().update(args.base), args.race)
    names = sorted(set(groups))

    def rates(ranks):
        res = {}
        for g in names:
            idx = [i for i, x in enumerate(groups) if x == g]
            res[g] = (sum(ranks[i] == 1 for i in idx) / len(idx),
                      sum(ranks[i] is not None and ranks[i] <= 3 for i in idx) / len(idx), len(idx))
        return res

    results = []
    b = rates(base)
    print(f"base [{args.base or 'default'}]  " + "  ".join(
        f"{g} n={b[g][2]} top1 {b[g][0]:.2%} top3 {b[g][1]:.2%}" for g in names))
    for v in variants:
        ranks = evaluate(rows, Tuning().update(args.base).update(v), args.race)
        r = rates(ranks)
        line, entry = [], {"variant": v}
        for g in names:
            idx = [i for i, x in enumerate(groups) if x == g]
            w = sum(ranks[i] == 1 and base[i] != 1 for i in idx)
            lo = sum(base[i] == 1 and ranks[i] != 1 for i in idx)
            p = sign_p(w, lo)
            net = {}
            for i in idx:
                net[rows[i]["id"]] = net.get(rows[i]["id"], 0) + (ranks[i] == 1) - (base[i] == 1)
            sw, sl = sum(v > 0 for v in net.values()), sum(v < 0 for v in net.values())
            ps = sign_p(sw, sl)
            line.append(f"{g} top1 {r[g][0]:.2%} ({r[g][0] - b[g][0]:+.2%}) top3 {r[g][1]:.2%} "
                        f"+{w}/-{lo} p={p:.3g} sent +{sw}/-{sl} p={ps:.3g}")
            entry[g] = {"top1": r[g][0], "top3": r[g][1], "wins": w, "losses": lo, "p": p,
                        "sentence_wins": sw, "sentence_losses": sl, "sentence_p": ps}
        results.append(entry)
        print(f"{v:<40} " + "  ".join(line))
    if args.json:
        Path(args.json).write_text(json.dumps({"base": args.base, "race": args.race, "results": results},
                                              indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
