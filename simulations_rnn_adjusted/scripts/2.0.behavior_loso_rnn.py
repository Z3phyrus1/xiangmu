#!/usr/bin/env python3
"""真实行为数据：两步 GRU、严格留一被试、连续右选概率。"""
from pathlib import Path
import argparse

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# 直接修改这些变量后运行；也可以使用同名命令行参数覆盖。
data_path = PROJECT_ROOT.parent / "data/behavior_for_behavior/data_nu.txt.xlsx"
output_root = PROJECT_ROOT / "results/behavior_loso_rnn/run1"
subjects = "all"             # 或 ["18", "19"]；实际 ID 以数据中的 id 为准
hidden_sizes = [1, 2, 4, 8]  # GRU 隐藏单元数
seeds = [1]
epochs = 200                # 固定轮数；不在测试被试上早停
batch_size = 512
learning_rate = .001
device = "cpu"
threads = 1
overwrite = False


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", type=Path, default=data_path)
    parser.add_argument("--output-root", type=Path, default=output_root)
    parser.add_argument("--subject", help="只运行一名留出被试，其他所有被试仍参与训练")
    parser.add_argument("--hidden-size", type=int, choices=[1, 2, 4, 8], help="只运行一个隐藏单元数")
    parser.add_argument("--seed", type=int, help="只运行一个随机种子")
    parser.add_argument("--epochs", type=int, default=epochs)
    parser.add_argument("--batch-size", type=int, default=batch_size)
    parser.add_argument("--learning-rate", type=float, default=learning_rate)
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default=device)
    parser.add_argument("--threads", type=int, default=threads)
    parser.add_argument("--overwrite", action="store_true", default=overwrite)
    args = parser.parse_args(argv)

    from behavior_loso_data import load_behavior_trials
    from behavior_loso import initialize_run, run_fold

    trials = load_behavior_trials(args.data_path)
    cohort = sorted(trials.subject.astype(str).unique().tolist())
    selected = [args.subject] if args.subject else (cohort if subjects == "all" else list(map(str, subjects)))
    if not selected or set(selected) - set(cohort):
        parser.error(f"所选被试不在数据中；可用 ID: {cohort}")
    hs = [args.hidden_size] if args.hidden_size is not None else hidden_sizes
    ss = [args.seed] if args.seed is not None else seeds
    if not (args.output_root / "run.json").exists():
        initialize_run(trials, args.output_root, data_path=args.data_path, hidden_sizes=hs, seeds=ss,
                       epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.learning_rate)
    print(f"[DATA] {len(cohort)} subjects; {len(trials)} dual trials; selected folds={len(selected) * len(hs) * len(ss)}", flush=True)
    for h in hs:
        for seed in ss:
            for subject in selected:
                run_fold(trials, subject, h, seed, args.output_root, data_path=args.data_path,
                         epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.learning_rate,
                         device=args.device, threads=args.threads, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
