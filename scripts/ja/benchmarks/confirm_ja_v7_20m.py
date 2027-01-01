"""Run the preregistered test confirmation of vimeml-ja-v7-20m (jv7_m8_d384_s1-c40) against the V4.2
deployment, with vimeml-ja-v6-20m as the guard, once
(docs/zh-CN/ja/benchmarks/confirmation-ja-v7-20m-plan.md).
One process, one GPU. Needs the finished v6-20m confirmation (outputs/benchmarks/ja-gen-confirmation/run-01).

usage:
  python -X utf8 scripts/ja/benchmarks/confirm_ja_v7_20m.py --preflight-only   # development only
  python -X utf8 scripts/ja/benchmarks/confirm_ja_v7_20m.py                    # opens the test splits
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from vimeml.benchmarks.ja_v7_20m_confirm import run  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    result = run(ROOT, args.device, args.preflight_only)
    print(json.dumps(result.get("decision", result), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
