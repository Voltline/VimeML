"""CLI for the preregistered one-shot vimeml-multi-v1 confirmation runner.

Plan: docs/zh-CN/multi/benchmarks/confirmation-multi-v1-plan.md.
Run preflight only before committing/opening tests if desired; the full run performs preflight
first and exits without writing consumption.json or opening any test/blind split if preflight fails.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from vimeml.benchmarks.multi_v1_confirm import run, run_worker  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="cuda", help="Device or comma-separated CUDA devices (e.g. cuda:0,cuda:1)")
    parser.add_argument("--preflight-only", action="store_true", help="Run development preflight checks only")
    parser.add_argument("--worker", help="Internal JSON worker payload")
    args = parser.parse_args()

    if args.worker:
        run_worker(ROOT, json.loads(args.worker))
        return
    result = run(ROOT, device=args.device, preflight_only=args.preflight_only)
    if args.preflight_only:
        print(json.dumps(result["preflight"], indent=1, ensure_ascii=False))
    else:
        print(json.dumps(result["decision"], indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
