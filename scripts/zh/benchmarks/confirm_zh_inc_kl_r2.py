"""Run the preregistered test/blind confirmation of inc-kl-r2 replacing rs-p05, once
(docs/zh-CN/zh/benchmarks/confirmation-zh-inc-kl-r2-plan.md).

usage:
  python -I -X utf8 scripts/zh/benchmarks/confirm_zh_inc_kl_r2.py --preflight-only
  python -I -X utf8 scripts/zh/benchmarks/confirm_zh_inc_kl_r2.py --device cuda:0,cuda:1,...
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from vimeml.benchmarks.zh_inc_kl_r2_confirm import run, run_worker  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--no-descriptive", action="store_true")
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        run_worker(ROOT, json.loads(args.worker))
        return
    result = run(ROOT, args.device, args.preflight_only, descriptive=not args.no_descriptive)
    print(json.dumps(result.get("decision", result), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
