"""第 4.3 节模块消融实验与第 4.4 节通信周期对比实验。"""

import argparse
import csv
import json
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from statistics import mean, stdev

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from chinese_run import run_async

GROUPS = ["Async-FedAvg", "Async-Age", "Async-Comp-Equal", "Async-Comp"]
PERIODS = [8, 16, 24, 48, 72]


def run_batch(config: argparse.Namespace) -> list[dict]:
    """执行一个周期和种子的训练，返回附带相对目录的各算法评估明细。"""
    print(f"通信周期 {config.period}，随机种子 {config.seed}", flush=True)
    batch = run_async.run_seed(config)
    relative = str(batch.relative_to(config.output_root.parent))
    with (batch / "summary.csv").open(encoding="utf-8", newline="") as stream:
        return [dict(period=config.period, batch=relative, **row) for row in csv.DictReader(stream)]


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
    parser.add_argument("--experiment", choices=["ablation", "period"], default="ablation",
                        help="period 对比通信周期，ablation 进行模块消融实验")
    parser.add_argument("--periods", nargs="+", type=int, help="通信周期，须为 8 的正整数倍")
    parser.add_argument("--groups", nargs="+", choices=GROUPS,
                        help="选择一个或多个算法，周期实验默认 Async-Comp，消融实验默认全部")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(5)))
    parser.add_argument("--epochs", type=int, default=8000)
    parser.add_argument("--gamma", type=float, default=0.3, help="通信周期实验的基准补偿系数")
    parser.add_argument("--gammas", nargs="+", type=float,
                        help="额外在周期 24 下运行 Async-Comp，自动跳过已有的基准系数")
    parser.add_argument("--half-life", type=float, default=24)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--output-root", type=Path,
                        default=run_async.ROOT / "result/async_contribution/experiments")
    args = parser.parse_args()
    period_only = args.experiment == "period"
    args.groups = args.groups or (["Async-Comp"] if period_only else GROUPS)
    args.periods = args.periods or (PERIODS if period_only else [24, 72])
    if any(p <= 0 or p % 8 for p in args.periods):
        parser.error("为保持四园区相对访问时刻不变，通信周期须为 8 的正整数倍")
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.periods)) != len(args.periods):
        parser.error("种子和周期均不可重复，以免重复统计")
    if args.gamma <= 0:
        parser.error("实验需使用正补偿系数")
    if args.gammas:
        if not period_only or "Async-Comp" not in args.groups:
            parser.error("--gammas 仅适用于包含 Async-Comp 的周期实验")
        if not all(0 <= g <= 1 for g in args.gammas):
            parser.error("--gammas 中的系数须在 [0, 1] 内")

    # 复用训练入口的参数校验和默认日期，避免两套训练配置发生偏差。
    config = run_async.parse_args([
        "--groups", *args.groups, "--seeds", *map(str, args.seeds),
        "--gamma", str(args.gamma), "--half-life", str(args.half_life),
        "--epochs", str(args.epochs), "--workers", str(args.workers),
        "--output-root", str(args.output_root),
    ])
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    root = config.output_root / ("period/" + stamp if period_only else stamp + "/ablation")
    root.mkdir(parents=True)
    (root / "config.json").write_text(json.dumps(vars(args), default=str, indent=2), encoding="utf-8")
    print(f"实验目录 {root}", flush=True)
    os.chdir(run_async.ROOT)
    seeds = config.seeds
    del config.seeds
    jobs = []
    # 周期实验按任务并行，避免单个任务内部再次创建进程池。
    if period_only:
        config.workers = 1
    for period in args.periods:
        config.period = period
        config.offsets = [period * n // 8 for n in (1, 3, 6, 8)]
        config.output_root = root / f"period_{period}"
        for seed in seeds:
            jobs.append(argparse.Namespace(**vars(config), seed=seed))
    # 基准周期已运行的系数直接复用。额外系数各占一个任务，共享进程数上限。
    for gamma in dict.fromkeys(args.gammas or []):
        if 24 in args.periods and gamma == args.gamma:
            continue
        for seed in seeds:
            job = argparse.Namespace(**vars(config), seed=seed)
            job.period, job.offsets = 24, [3, 9, 18, 24]
            job.output_root = root / "period_24"
            job.groups = ["Async-Comp"]
            job.gamma, job.gammas = gamma, [gamma]
            jobs.append(job)
    rows = []
    if period_only and args.workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs)),
                                 mp_context=multiprocessing.get_context("spawn")) as pool:
            pending = [pool.submit(run_batch, job) for job in jobs]
            for future in as_completed(pending):
                rows.extend(future.result())
                rows.sort(key=lambda row: (row["period"], int(row["seed"])))
                save_results(root, rows)
    else:
        for job in jobs:
            rows.extend(run_batch(job))
            save_results(root, rows)
    print(f"实验完成，汇总表 {root / 'summary.csv'}")


if __name__ == "__main__":
    main()
