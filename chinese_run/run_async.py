"""沿用异构 IDDPG 训练环境，仅将联邦通信改为各园区错峰访问模型中心。"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import asdict
import json
import math
import multiprocessing
import os
import random
import sys
from datetime import date, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from chinese_run.async_center import ModelCenter, visit
from chinese_run.aggregation import Policy
from flcore.algorithm.IDDPG import IDDPG
from flcore.Env.multi_env import MultiBatteryCoordinator
from flcore.train.train_common import (
    default_presets, flatten_actions, flatten_obs, infer_dims, list_by_agents,
    load_series_split, save_action_config,
)
from flcore.utils.dispatch_evaluation import evaluate_training_day


def parse_args() -> argparse.Namespace:
    """检查通信时刻与日期，默认在训练起始日无噪声评估。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2, help="最多同时训练的实验组数，设为 1 串行运行")
    parser.add_argument("--groups", nargs="+",
                        choices=["Async-FedAvg", "Async-Age", "A", "B", "C", "C1", "C3"],
                        help="异步基线用 --groups Async-FedAvg Async-Age，省略时沿用原 A 入口")
    parser.add_argument("--shift-limit", type=float, default=0.01, help="C1 批平均动作平方距离上限")
    parser.add_argument("--beta-steps", type=int, default=20, help="C1 在 [0,1] 的等分数")
    parser.add_argument("--trial-ratio", type=float, default=0.05)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-external", type=float, default=0.1)
    parser.add_argument("--tolerance", type=float, default=0.05)
    parser.add_argument("--epochs", type=int, default=8000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train-days", type=int, default=1)
    parser.add_argument("--train-date", default="2019-01-01")
    parser.add_argument("--eval-date", help="单日评估日期，默认与 --train-date 一致")
    parser.add_argument("--period", type=int, default=24, help="访问周期（环境步）")
    parser.add_argument("--offsets", type=int, nargs=4, default=[3, 9, 18, 24],
                        help="按园区顺序设置周期内访问步，从 1 开始")
    parser.add_argument("--half-life", type=float, default=24, help="缓存半衰期（环境步）")
    parser.add_argument("--self-score", type=float, default=1.0, help="本地基准分")
    parser.add_argument("--output-root", type=Path, default=ROOT / "result" / "async_contribution")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers 必须为正整数")
    if not math.isfinite(args.shift_limit) or args.shift_limit < 0 or args.beta_steps < 1:
        parser.error("动作偏移上限必须为有限非负数，网格等分数必须为正整数")
    if args.groups and len(set(args.groups)) != len(args.groups):
        parser.error("实验组不可重复")
    if not (0 < args.trial_ratio < 1 and 0 < args.max_external <= 1):
        parser.error("试聚合比例应在 (0,1)，外部权重上限应在 (0,1]")
    if not all(math.isfinite(x) and x > 0 for x in (args.temperature, args.tolerance)):
        parser.error("温度与负贡献容忍度必须为有限正数")
    if min(args.epochs, args.train_days) < 1 or not 0 <= args.seed < 2**32:
        parser.error("训练回合和天数须为正，种子须在 0 到 2^32-1 之间")
    if len(set(args.offsets)) != 4 or not all(1 <= n <= args.period for n in args.offsets):
        parser.error("四个访问步必须互异且在 1 至 period 内")
    if not all(math.isfinite(x) and x > 0 for x in (args.half_life, args.self_score)):
        parser.error("半衰期和本地基准分必须为有限正数")
    try:
        args.train_date = date.fromisoformat(args.train_date).isoformat()
        if args.eval_date is None:
            args.eval_date = args.train_date
        args.eval_date = date.fromisoformat(args.eval_date).isoformat()
    except ValueError:
        parser.error("日期格式应为 YYYY-MM-DD")
    args.output_root = args.output_root.resolve()
    return args


def train(args: argparse.Namespace, output: Path, policy: Policy = Policy()) -> dict:
    """按原训练节奏推进全部园区，跨回合保留中心快照和时钟，结果写入新目录。"""
    presets = default_presets(compact_actions=True)
    series, _, _, train_idx, _ = load_series_split(
        train_days=args.train_days, test_days=0, train_start_date=args.train_date,
    )
    env = MultiBatteryCoordinator(series, **presets.env_kwargs)
    try:
        obs_dims, act_dims, limits, agents = infer_dims(env)
        if len(agents) != len(args.offsets):
            raise ValueError(f"访问步数量与园区数不一致 {agents}")
        for i, agent in enumerate(agents):
            env.action_spaces[agent].seed(args.seed + i)
        model = IDDPG(obs_dims, act_dims, limits, **presets.algo_kwargs,
                      action_names=[env.envs[a].action_names for a in agents])
        save_action_config(output, env)
        schedule = {offset: i for i, offset in enumerate(args.offsets)}
        center = ModelCenter()
        rng = random.Random(args.seed)
        counts = dict(empty=0, filtered=0, rejected=0, accepted=0)
        external = 0.0
        horizon = len(train_idx)
        rewards = np.zeros((len(agents), args.epochs), dtype=np.float32)
        step = 0
        ready = False
        with (output / "communication.jsonl").open("w", encoding="utf-8") as log:
            for episode in range(args.epochs):
                obs, _ = env.reset()
                for t in range(horizon):
                    states = list_by_agents(obs, agents)
                    if step < presets.noise_warmup_steps:
                        actions = [env.action_spaces[a].sample() for a in agents]
                    else:
                        actions = model.select_actions(states, noise_scale=0.3 * (1 - t / horizon))
                    obs, reward, term, trunc, _ = env.step(dict(zip(agents, actions, strict=True)))
                    values = list_by_agents(reward, agents)
                    done = [bool(term[a]) or bool(trunc[a]) for a in agents]
                    model.replay.add(flatten_obs(states), flatten_actions(actions), values,
                                     flatten_obs(list_by_agents(obs, agents)), done)
                    rewards[:, episode] += np.asarray(values, dtype=np.float32)
                    step += 1
                    if step % 3 == 0:
                        model.update(record_descriptors=False)
                        ready = model.replay.size() >= model.batch_size
                    # 等第一次有效更新后才开始通信，避免未训练的 Critic 决定权重。
                    receiver = schedule.get((step - 1) % args.period + 1)
                    if ready and receiver is not None:
                        event = visit(model, center, receiver, step, rng,
                                      args.half_life, args.self_score, policy)
                        counts[event["decision"]] += 1
                        external += 1 - event["self_weight"]
                        event.update(episode=episode + 1, agent=agents[receiver])
                        print(json.dumps(event, allow_nan=False), file=log, flush=True)
                    if all(done):
                        break
                rewards[:, episode] = rewards[:, episode] / (t + 1) * 24
                if (episode + 1) % 100 == 0 or episode + 1 == args.epochs:
                    print(f"[{output.name}] 回合 {episode + 1}/{args.epochs}，累计步数 {step}", flush=True)
        if len(center.latest) < 2:
            print(f"[{output.name}] 本次训练不足以评估其他园区，请增加回合数")
        model.save_to_directory(str(output / "models"), fed=True)
        np.savez(output / "rewards.npz", rewards=rewards)
        visits = sum(counts.values())
        return dict(visits=visits, **counts, acceptance_rate=counts["accepted"] / max(1, visits),
                    mean_external=external / max(1, visits),
                    last100_reward=float(rewards[:, -100:].sum(axis=0).mean()))
    finally:
        env.close()


def run_group(args: argparse.Namespace, output: Path, group: str, policy: Policy) -> dict:
    """每组重置随机源、缓存和网络，保存独立结果并返回汇总行。"""
    torch.set_num_threads(1)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    print(f"[{group}] PID={os.getpid()} 结果目录 {output}", flush=True)
    config = dict(vars(args), group=group, policy=asdict(policy))
    (output / "config.json").write_text(json.dumps(config, default=str, indent=2), encoding="utf-8")
    metrics = train(args, output, policy)
    result = evaluate_training_day(output / "models", args.eval_date, compact_actions=True,
                                   federated=True, algorithm="IDDPG")
    (output / "evaluation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[{group}] {args.eval_date} 评估日系统成本 {result['system_cost_cny']:.2f} CNY", flush=True)
    return dict(group=group, seed=args.seed, system_cost_cny=result["system_cost_cny"],
                carbon_cost_cny=result["system_carbon_cost_cny"], **metrics,
                **result["park_costs_cny"])


def save_summary(output: Path, groups: list[str], rows: dict[str, dict]) -> None:
    """主进程按指定组序写入已完成的结果，跳过尚未返回的实验组。"""
    temporary = output / "summary.csv.tmp"
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(next(iter(rows.values()))))
        writer.writeheader()
        writer.writerows(rows[group] for group in groups if group in rows)
    temporary.replace(output / "summary.csv")


def main() -> None:
    """按实验组分配进程，组内沿用原训练与通信调度。"""
    args = parse_args()
    os.chdir(ROOT)
    groups = args.groups or ["A"]
    workers = min(args.workers, len(groups))
    output = args.output_root / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True)
    relative = dict(trial_ratio=args.trial_ratio, relative=True, temperature=args.temperature,
                    max_external=args.max_external, tolerance=args.tolerance)
    policies = {
        "Async-FedAvg": Policy(competition="equal"),
        "Async-Age": Policy(competition="age_only"),
        "A": Policy(),
        "B": Policy(trial_ratio=args.trial_ratio),
        "C": Policy(**relative),
        "C1": Policy(competition="action_shift", shift_limit=args.shift_limit,
                     beta_steps=args.beta_steps),
        "C3": Policy(trial_ratio=args.trial_ratio, temperature=args.temperature,
                     competition="stability"),
    }
    if args.groups:
        (output / "config.json").write_text(json.dumps(vars(args), default=str, indent=2), encoding="utf-8")
    jobs = {}
    for group in groups:
        directory = output / group if args.groups else output
        if args.groups:
            directory.mkdir()
        jobs[group] = (args, directory, group, policies[group])
    rows = {}
    if workers == 1:
        for group in groups:
            rows[group] = run_group(*jobs[group])
            save_summary(output, groups, rows)
        return

    # 使用 spawn，避免子进程继承已初始化的 CUDA 上下文。
    failures = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        pending = {pool.submit(run_group, *job): group for group, job in jobs.items()}
        for future in as_completed(pending):
            group = pending[future]
            try:
                rows[group] = future.result()
            except Exception as exc:
                print(f"[{group}] 训练或评估失败 {exc}", file=sys.stderr, flush=True)
                failures.append((group, exc))
                continue
            save_summary(output, groups, rows)
    if failures:
        names = ", ".join(group for group, _ in failures)
        raise RuntimeError(f"以下实验组运行失败 {names}") from failures[0][1]


if __name__ == "__main__":
    main()
