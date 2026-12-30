"""用线程池调度独立训练进程，统一比较三个 CentralizedActor 方案。"""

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
PRESETS = {
    "V1": ["--no-shared-policy", "--no-global-context", "--gate-global-weight", "0",
           "--no-gate-projection", "--no-storage-mapping"],
    "V6": ["--shared-policy", "--global-context", "--storage-mapping"],
    "V5.1": ["--shared-policy", "--global-context", "--no-storage-mapping"],
}


def parse_args() -> argparse.Namespace:
    """读取并行实验参数，重复版本只运行一次，线程数按并发量分配。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", nargs="+", type=str.upper, choices=PRESETS, default=list(PRESETS))
    parser.add_argument("--workers", "-w", type=int, default=3, help="同时训练的方案数")
    parser.add_argument("--threads", type=int, help="每个方案使用的 CPU 线程数")
    parser.add_argument("--epochs", "--episodes", "-e", type=int, default=8000)
    parser.add_argument("--train-date", default="2019-01-01")
    parser.add_argument("--train-days", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seq-len", "--sequence-length", type=int, default=8)
    parser.add_argument("--eta-fc-e", type=float, default=0.55,
                        help="三组统一发电效率，余热效率为 0.80 减去该值")
    parser.add_argument("--output", type=Path, help="指定新的实验目录")
    parser.add_argument("--dry-run", action="store_true", help="仅打印训练命令，不启动训练")
    args = parser.parse_args()
    args.run = list(dict.fromkeys(args.run))
    args.workers = min(args.workers, len(args.run))
    if min(args.workers, args.epochs, args.train_days, args.batch_size, args.seq_len) < 1:
        parser.error("并发数、轮数、天数、批量大小和窗口长度均须为正数")
    if args.threads is None:
        args.threads = min(4, max(1, (os.cpu_count() or 1) // args.workers))
    if args.threads < 1 or not 0 < args.eta_fc_e <= 0.80 or not 0 <= args.seed < 2**32:
        parser.error("请检查线程数、燃料电池效率和随机种子")
    return args


def command_for(name: str, args: argparse.Namespace, output: Path) -> list[str]:
    """构造单方案命令，显式统一氢储能倍率、效率和训练条件。"""
    return [
        sys.executable, "-u", str(ROOT / "centralizedTrain" / "train.py"),
        "--run", "CentralizedActor", "--output", str(output / name),
        "--rated-hydrogen-action", "--eta-fc-e", str(args.eta_fc_e),
        "--epochs", str(args.epochs), "--train-date", args.train_date,
        "--train-days", str(args.train_days), "--seed", str(args.seed),
        "--batch-size", str(args.batch_size), "--seq-len", str(args.seq_len),
        "--threads", str(args.threads), *PRESETS[name],
    ]


def run_one(name: str, args: argparse.Namespace, output: Path) -> tuple[np.ndarray, np.ndarray]:
    """分离各组随机数状态和模型输出，返回按园区和轮次排列的奖励及成本。"""
    log = output / f"{name}.log"
    env = dict(os.environ, OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads),
               PYTHONIOENCODING="utf-8")
    print(f"{name} 开始，日志 {log}", flush=True)
    command = command_for(name, args, output)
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
                print(f"[{name}] {line.rstrip()}", flush=True)
                last_report = now
                estimating = ready
        if process.wait():
            raise subprocess.CalledProcessError(process.returncode, command)
    folder = output / name / "CentralizedActor"
    with np.load(folder / "rewards.npz") as rewards, np.load(folder / "costs.npz") as costs:
        return rewards["rewards"], costs["costs"]


def main() -> None:
    """并行执行选定版本，主线程汇总成功结果，单组失败不打断其他组。"""
    args = parse_args()
    output = (args.output or ROOT / "result" / "CentralizedActor" /
              datetime.now().strftime("%Y%m%d_%H%M%S_%f")).resolve()
    if args.dry_run:
        for name in args.run:
            print(name, subprocess.list2cmdline(command_for(name, args, output)))
        return
    output.mkdir(parents=True, exist_ok=False)
    (output / "config.json").write_text(json.dumps(
        {**vars(args), "output": str(output), "rated_hydrogen_action": True,
         "variants": {name: PRESETS[name] for name in args.run}}, indent=2), encoding="utf-8")
    rewards, costs, failures = {}, {}, []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(run_one, name, args, output): name for name in args.run}
        for future in as_completed(jobs):
            name = jobs[future]
            try:
                rewards[name], costs[name] = future.result()
            except (subprocess.CalledProcessError, OSError, ValueError, KeyError) as exc:
                failures.append(name)
                print(f"{name} 失败，请检查 {output / (name + '.log')}，{exc}", file=sys.stderr)
                continue
            np.savez(output / "result_arrays.npz", **rewards)
            np.savez(output / "cost_arrays.npz", **costs)
            tail = costs[name].sum(axis=0)[-500:]
            print(f"{name} 完成，训练末 {len(tail)} 轮日均运行成本 {tail.mean():.2f}", flush=True)
    if failures:
        raise SystemExit(f"失败方案 {failures}，其余结果保存在 {output}")
    print(f"全部完成，结果保存在 {output}")


if __name__ == "__main__":
    main()
