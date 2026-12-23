"""第 4.3 节模块消融实验。按通信周期和种子分批运行，组内并行。"""

import argparse
import csv
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from statistics import mean, stdev

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from chinese_run import run_async

GROUPS = ["Async-FedAvg", "Async-Age", "Async-Comp-Equal", "Async-Comp"]
OFFSETS = {24: [3, 9, 18, 24], 72: [9, 27, 54, 72]}


def save_results(root: Path, rows: list[dict]) -> None:
    """每批完成后更新逐种子明细与成本统计，单种子时样本标准差留空。"""
    costs = {}
    for row in rows:
        key = (row["period"], row["group"])
        costs.setdefault(key, []).append(float(row["system_cost_cny"]) / 10000)
    stats = [
        dict(period=period, group=group, n=len(values), mean_wan=mean(values),
             std_wan=stdev(values) if len(values) > 1 else None)
        for (period, group), values in costs.items()
    ]
    for name, records in [("details.csv", rows), ("summary.csv", stats)]:
        temporary = root / (name + ".tmp")
        with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        temporary.replace(root / name)


def main() -> None:
    """使用同一训练及评估环境，对每个周期运行配对的随机种子。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=["ablation"], default="ablation")
    parser.add_argument("--periods", nargs="+", type=int, choices=list(OFFSETS), default=list(OFFSETS))
    parser.add_argument("--groups", nargs="+", choices=GROUPS, default=GROUPS)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(5)))
    parser.add_argument("--epochs", type=int, default=8000)
    parser.add_argument("--gamma", type=float, default=0.3)
    parser.add_argument("--half-life", type=float, default=24)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--output-root", type=Path,
                        default=run_async.ROOT / "result/async_contribution/experiments")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.periods)) != len(args.periods):
        parser.error("种子和周期均不可重复，以免重复统计")
    if args.gamma <= 0:
        parser.error("消融实验需使用正补偿系数")

    # 复用训练入口的参数校验和默认日期，避免两套训练配置发生偏差。
    config = run_async.parse_args([
        "--groups", *args.groups, "--seeds", *map(str, args.seeds),
        "--gamma", str(args.gamma), "--half-life", str(args.half_life),
        "--epochs", str(args.epochs), "--workers", str(args.workers),
        "--output-root", str(args.output_root),
    ])
    root = config.output_root / datetime.now().strftime("%Y%m%d_%H%M%S_%f") / "ablation"
    root.mkdir(parents=True)
    (root / "config.json").write_text(json.dumps(vars(args), default=str, indent=2), encoding="utf-8")
    print(f"消融实验目录 {root}", flush=True)
    os.chdir(run_async.ROOT)
    seeds = config.seeds
    del config.seeds
    rows = []
    for period in args.periods:
        config.period = period
        config.offsets = OFFSETS[period]
        config.output_root = root / f"period_{period}"
        for seed in seeds:
            print(f"通信周期 {period}，随机种子 {seed}", flush=True)
            batch = run_async.run_seed(argparse.Namespace(**vars(config), seed=seed))
            with (batch / "summary.csv").open(encoding="utf-8", newline="") as stream:
                for row in csv.DictReader(stream):
                    rows.append(dict(period=period, batch=str(batch.relative_to(root)), **row))
            save_results(root, rows)
    print(f"消融实验完成，汇总表 {root / 'summary.csv'}")


if __name__ == "__main__":
    main()
