#!/usr/bin/env python3
"""汇总行为 RNN 的留一被试预测；不同随机种子分别统计。"""
from pathlib import Path
import argparse

output_root = Path(__file__).resolve().parents[1] / "results/behavior_loso_rnn/run1"
allow_partial = False


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=output_root)
    parser.add_argument("--allow-partial", action="store_true", default=allow_partial,
                        help="显式允许缺折；输出会标记 complete=False")
    args = parser.parse_args(argv)
    from behavior_loso import summarize_run
    summarize_run(args.output_root, allow_partial=args.allow_partial)


if __name__ == "__main__":
    main()
