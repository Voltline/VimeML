"""Case-by-case agreement between a simulator run (vime_sim.py cases.jsonl) and a phone eval run
(Vime Scripts/eval.sh: out_*.jsonl with `id` f<N>/a<N>, `kind`, `text`, `prod` = keyboard candidates).

    python -X utf8 scripts/zh/vime_sim/compare_phone.py SIM_CASES.jsonl PHONE_RUN_DIR [--cases PHONE_CASES.json]

Cases pair on the sentence number and the keys typed. Prints counts, rates and case ids only.
"""
import argparse
import glob
import json
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sim")
    ap.add_argument("phone")
    ap.add_argument("--show", type=int, default=30, help="disagreeing case ids to list per group")
    args = ap.parse_args()
    keys = {c["id"]: c["keys"] for c in json.load(open(os.path.join(args.phone, "cases.json"), encoding="utf-8"))}
    phone = {}
    for path in glob.glob(os.path.join(args.phone, "out_*.jsonl")):
        for line in open(path, encoding="utf-8"):
            if line.strip():
                row = json.loads(line)
                phone[(int(row["id"][1:]), keys[row["id"]])] = row
    sim = {}
    for line in open(args.sim, encoding="utf-8"):
        row = json.loads(line)
        sim[(int(row["id"]), row["input"])] = row
    groups = {}
    for key, p in phone.items():
        s = sim.get(key)
        if s is None:
            continue
        g = groups.setdefault(p["kind"], {"n": 0, "same_top1": 0, "phone_top1": 0, "sim_top1": 0,
                                          "phone_top3": 0, "sim_top3": 0, "both": 0, "phone_only": [],
                                          "sim_only": [], "differ": []})
        target = p["text"]
        ph1, sm1 = bool(p["prod"]) and p["prod"][0] == target, s["rank"] == 1
        g["n"] += 1
        g["same_top1"] += bool(p["prod"]) and bool(s["top"]) and p["prod"][0] == s["top"][0]
        g["phone_top1"] += ph1
        g["sim_top1"] += sm1
        g["phone_top3"] += target in p["prod"][:3]
        g["sim_top3"] += s["rank"] is not None and s["rank"] <= 3
        g["both"] += ph1 and sm1
        if ph1 and not sm1:
            g["phone_only"].append(p["id"])
        elif sm1 and not ph1:
            g["sim_only"].append(p["id"])
        elif not (p["prod"] and s["top"] and p["prod"][0] == s["top"][0]):
            g["differ"].append(p["id"])
    print(f"paired cases: {sum(g['n'] for g in groups.values())} of {len(phone)} phone cases")
    for kind, g in sorted(groups.items()):
        n = g["n"]
        print(f"\n[{kind}] n={n}  same top1 {g['same_top1']} ({g['same_top1'] / n:.1%})")
        print(f"  top1  phone {g['phone_top1'] / n:.1%}  sim {g['sim_top1'] / n:.1%}   "
              f"top3  phone {g['phone_top3'] / n:.1%}  sim {g['sim_top3'] / n:.1%}")
        print(f"  hit on both {g['both']}, phone only {len(g['phone_only'])}, sim only {len(g['sim_only'])}, "
              f"both miss with different tops {len(g['differ'])}")
        for name in ("phone_only", "sim_only", "differ"):
            if g[name]:
                print(f"  {name}: {' '.join(g[name][:args.show])}")


if __name__ == "__main__":
    main()
