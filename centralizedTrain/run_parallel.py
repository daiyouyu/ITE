"""并行运行结构化集中策略和 C-DDPG 基线，支持多随机种子。"""

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from time import monotonic

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
V1_FLAGS = ["--no-shared-policy", "--gate-global-weight", "0", "--no-gate-projection"]
BASELINE = "V1-Baseline"
PRESETS = {
    "C-DDPG": ["--no-storage-mapping"],
    BASELINE: [*V1_FLAGS, "--no-global-context", "--no-storage-mapping"],
    "V7": [*V1_FLAGS, "--no-global-context", "--storage-clip"],
    "V8": [*V1_FLAGS, "--global-context", "--storage-clip"],
    "V6": ["--shared-policy", "--global-context", "--storage-mapping"],
    "V5.1": ["--shared-policy", "--global-context", "--no-storage-mapping"],
}


def parse_args() -> argparse.Namespace:
    """读取并行实验参数，重复版本只运行一次，线程数按并发量分配。"""
    parser = argparse.ArgumentParser(description=__doc__)
    names = {name.upper(): name for name in PRESETS}
    names["V1"] = BASELINE
    names["CDDPG"] = names["CENTRALIZEDDDPG"] = "C-DDPG"
    parser.add_argument("--run", nargs="+", type=lambda name: names.get(name.upper(), name),
                        choices=PRESETS, default=[BASELINE, "V7", "V8"])
    parser.add_argument("--workers", "-w", type=int, default=3, help="所有种子合计的并发训练进程上限")
    parser.add_argument("--threads", type=int, help="每个方案使用的 CPU 线程数")
    parser.add_argument("--epochs", "--episodes", "-e", type=int, default=8000)
    parser.add_argument("--train-date", default="2019-01-01")
    parser.add_argument("--train-days", type=int, default=1)
    seeds = parser.add_mutually_exclusive_group()
    seeds.add_argument("--seed", type=int, help="单个随机种子，默认 0")
    seeds.add_argument("--seeds", nargs="+", type=int, help="各方案共用的种子列表，例如 0 1 2 3")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seq-len", "--sequence-length", type=int, default=8)
    parser.add_argument("--eta-el", type=float, default=0.80, help="园区4电解槽制氢效率")
    parser.add_argument("--eta-fc-e", type=float, default=0.75,
                        help="各方案统一发电效率，余热效率为 0.90 减去该值")
    parser.add_argument("--output", type=Path, help="指定新的实验目录")
    parser.add_argument("--dry-run", action="store_true", help="仅打印训练命令，不启动训练")
    args = parser.parse_args()
    args.run = list(dict.fromkeys(args.run))
    args.seeds = list(dict.fromkeys(args.seeds or [args.seed if args.seed is not None else 0]))
    args.seed = args.seeds[0] if len(args.seeds) == 1 else None
    args.workers = min(args.workers, len(args.run) * len(args.seeds))
    if min(args.workers, args.epochs, args.train_days, args.batch_size, args.seq_len) < 1:
        parser.error("并发数、轮数、天数、批量大小和窗口长度均须为正数")
    if args.threads is None:
        args.threads = min(4, max(1, (os.cpu_count() or 1) // args.workers))
    if any(not 0 <= seed < 2**32 for seed in args.seeds):
        parser.error("每个随机种子必须在 0 到 2^32-1 之间")
    if not 0 < args.eta_el <= 1:
        parser.error("--eta-el 必须在 (0, 1] 内")
    if args.threads < 1 or not 0 < args.eta_fc_e <= 0.80:
        parser.error("请检查线程数和燃料电池效率")
    return args


def command_for(name: str, args: argparse.Namespace, output: Path, seed: int) -> list[str]:
    """构造单方案命令，显式统一氢储能倍率、效率和训练条件。"""
    return [
        sys.executable, "-u", str(ROOT / "centralizedTrain" / "train.py"),
        "--run", "C-DDPG" if name == "C-DDPG" else "CentralizedActor",
        "--output", str(output / name),
        "--rated-hydrogen-action", "--eta-el", str(args.eta_el), "--eta-fc-e", str(args.eta_fc_e),
        "--epochs", str(args.epochs), "--train-date", args.train_date,
        "--train-days", str(args.train_days), "--seed", str(seed),
        "--batch-size", str(args.batch_size), "--seq-len", str(args.seq_len),
        "--threads", str(args.threads), *PRESETS[name],
    ]


def run_one(name: str, args: argparse.Namespace, output: Path, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """分离各组随机数状态和模型输出，返回按园区和轮次排列的奖励及成本。"""
    log = output / f"{name}.log"
    env = dict(os.environ, OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads),
               PYTHONIOENCODING="utf-8")
    label = f"seed_{seed}/{name}"
    print(f"{label} 开始，日志 {log}", flush=True)
    command = command_for(name, args, output, seed)
    with log.open("w", encoding="utf-8", buffering=1) as stream, subprocess.Popen(
        command, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        encoding="utf-8", errors="replace",
    ) as process:
        last_report = None
        estimating = False
        for line in process.stdout:
            stream.write(line)
            if "预计剩余" not in line:
                continue
            # 日志保留每轮明细，终端立即显示首个有效估计，之后每组约每 10 秒刷新。
            now = monotonic()
            ready = "预热中" not in line
            if (last_report is None or (ready and not estimating) or now - last_report >= 10
                    or f" {args.epochs}/{args.epochs} " in line):
                print(f"[{label}] {line.rstrip()}", flush=True)
                last_report = now
                estimating = ready
        if process.wait():
            raise subprocess.CalledProcessError(process.returncode, command)
    folder = output / name / ("C-DDPG" if name == "C-DDPG" else "CentralizedActor")
    with np.load(folder / "rewards.npz") as rewards, np.load(folder / "costs.npz") as costs:
        return rewards["rewards"], costs["costs"]


def main() -> None:
    """并行执行选定版本，主线程汇总成功结果，单组失败不打断其他组。"""
    args = parse_args()
    output = (args.output or ROOT / "result" / "CentralizedActor" /
              datetime.now().strftime("%Y%m%d_%H%M%S_%f")).resolve()
    # 单种子保留原目录层级，多个种子分别保存同名方案及汇总数组。
    folders = {seed: output / f"seed_{seed}" if len(args.seeds) > 1 else output
               for seed in args.seeds}
    if args.dry_run:
        for seed, folder in folders.items():
            for name in args.run:
                print(f"seed_{seed}/{name}", subprocess.list2cmdline(command_for(name, args, folder, seed)))
        return
    output.mkdir(parents=True, exist_ok=False)
    (output / "config.json").write_text(json.dumps(
        {**vars(args), "output": str(output), "rated_hydrogen_action": True,
         "variants": {name: PRESETS[name] for name in args.run}}, indent=2), encoding="utf-8")
    rewards = {seed: {} for seed in args.seeds}
    costs = {seed: {} for seed in args.seeds}
    failures = []
    for folder in folders.values():
        if folder != output:
            folder.mkdir()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(run_one, name, args, folder, seed): (seed, name)
                for seed, folder in folders.items() for name in args.run}
        for future in as_completed(jobs):
            seed, name = jobs[future]
            folder = folders[seed]
            label = f"seed_{seed}/{name}"
            try:
                rewards[seed][name], costs[seed][name] = future.result()
            except (subprocess.CalledProcessError, OSError, ValueError, KeyError) as exc:
                failures.append(label)
                print(f"{label} 失败，请检查 {folder / (name + '.log')}，{exc}", file=sys.stderr)
                continue
            np.savez(folder / "result_arrays.npz", **rewards[seed])
            np.savez(folder / "cost_arrays.npz", **costs[seed])
            tail = costs[seed][name].sum(axis=0)[-500:]
            print(f"{label} 完成，训练末 {len(tail)} 轮日均运行成本 {tail.mean():.2f}", flush=True)
    if failures:
        raise SystemExit(f"失败方案 {failures}，其余结果保存在 {output}")
    print(f"全部完成，结果保存在 {output}")


if __name__ == "__main__":
    main()
