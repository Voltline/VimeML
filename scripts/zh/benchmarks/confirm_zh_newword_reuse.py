"""Run the preregistered test confirmation of rs-p05 (new-word reuse) against colloq-c40, once
(docs/zh-CN/zh/benchmarks/confirmation-zh-newword-reuse-plan.md).

usage:
  python -I -X utf8 scripts/zh/benchmarks/confirm_zh_newword_reuse.py --preflight-only   # development only
  python -I -X utf8 scripts/zh/benchmarks/confirm_zh_newword_reuse.py                    # opens the r2 test splits
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from vimeml.benchmarks.zh_newword_reuse_confirm import generate_one, run  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--no-descriptive", action="store_true")
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        generate_one(ROOT, json.loads(args.worker))
        return
    result = run(ROOT, args.device, args.preflight_only, descriptive=not args.no_descriptive)
    print(json.dumps(result.get("decision", result), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
