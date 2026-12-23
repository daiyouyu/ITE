"""在相同异构园区环境中训练 IDDPG 基线和错峰通信的异步联邦策略。"""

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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """检查通信时刻与日期，默认在训练起始日无噪声评估。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2, help="最多同时训练的实验组数，设为 1 串行运行")
    parser.add_argument("--groups", nargs="+",
                        choices=["IDDPG", "Async-FedAvg", "Async-Age", "Async-Rate", "Async-Comp",
                                 "Async-Comp-Equal", "Async-AdaptiveComp", "Async-RelativeRate", "A", "B"],
                        help="默认运行自适应补偿和相对速率两组")
    parser.add_argument("--alpha", type=float, default=10.0, help="相对漂移衰减系数")
    parser.add_argument("--smoothing", type=float, default=0.9, help="速率滑动平均的历史权重")
    coefficients = parser.add_mutually_exclusive_group()
    coefficients.add_argument("--gamma", type=float, help="两种固定轨迹补偿组的系数，默认 0.5")
    coefficients.add_argument("--gammas", nargs="+", type=float, help="为 Async-Comp 批量比较固定系数")
    parser.add_argument("--trial-ratio", type=float, default=0.05, help="仅旧 B 组使用")
    parser.add_argument("--epochs", type=int, default=8000)
    parser.add_argument("--seeds", "--seed", nargs="+", type=int, default=[0],
                        help="按顺序运行一个或多个随机种子，每个种子独立保存结果，默认 0")
    parser.add_argument("--train-days", type=int, default=1)
    parser.add_argument("--train-date", default="2019-01-01")
    parser.add_argument("--eval-date", help="单日评估日期，默认与 --train-date 一致")
    parser.add_argument("--period", type=int, default=24, help="访问周期（环境步）")
    parser.add_argument("--offsets", type=int, nargs=4, default=[3, 9, 18, 24],
                        help="按园区顺序设置周期内访问步，从 1 开始")
    parser.add_argument("--half-life", type=float, default=24, help="缓存半衰期（环境步）")
    parser.add_argument("--self-score", type=float, default=1.0, help="本地基准分")
    parser.add_argument("--output-root", type=Path, default=ROOT / "result" / "async_contribution")
    args = parser.parse_args(argv)
    if args.groups is None:
        args.groups = ["Async-Comp"] if args.gammas or args.gamma is not None else [
            "Async-AdaptiveComp", "Async-RelativeRate"
        ]
    if args.gamma is None:
        args.gamma = 0.5
    if args.gammas:
        if "Async-Comp" not in args.groups:
            parser.error("--gammas 需要包含 Async-Comp")
        if len(set(args.gammas)) != len(args.gammas) or not all(0 <= g <= 1 for g in args.gammas):
            parser.error("--gammas 必须为 [0,1] 内互不重复的数值")
    if args.workers < 1:
        parser.error("--workers 必须为正整数")
    if not math.isfinite(args.alpha) or args.alpha < 0:
        parser.error("--alpha 必须为有限非负数")
    if not 0 <= args.smoothing < 1 or not 0 <= args.gamma <= 1:
        parser.error("--smoothing 应在 [0,1)，--gamma 应在 [0,1]")
    if len(set(args.groups)) != len(args.groups):
        parser.error("实验组不可重复")
    if not 0 < args.trial_ratio < 1:
        parser.error("试聚合比例应在 (0,1)")
    if min(args.epochs, args.train_days) < 1:
        parser.error("训练回合和天数须为正")
    if not all(0 <= seed < 2**32 for seed in args.seeds):
        parser.error("--seeds 中的每个种子须在 0 到 2^32-1 之间")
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


def train(args: argparse.Namespace, output: Path, policy: Policy | None = Policy()) -> dict:
    """返回训练统计。policy 为 None 时各园区独立训练 Actor 和 Critic，不建立模型中心。"""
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
        # 联邦组按动作清单初始化相同主干，独立组不复制其他园区的初始参数。
        action_names = [env.envs[a].action_names for a in agents] if policy is not None else None
        model = IDDPG(obs_dims, act_dims, limits, **presets.algo_kwargs, action_names=action_names)
        save_action_config(output, env)
        schedule = {offset: i for i, offset in enumerate(args.offsets)}
        center = ModelCenter(policy, args.smoothing) if policy is not None else None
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
                    # 等第一次有效更新后才开始通信，保持各组的首次访问时刻一致。
                    receiver = schedule.get((step - 1) % args.period + 1)
                    if center is not None and ready and receiver is not None:
                        event = visit(model, center, receiver, step, rng,
                                      args.half_life, args.self_score, args.alpha, args.gamma)
                        counts[event["decision"]] += 1
                        external += 1 - event["self_weight"]
                        event.update(episode=episode + 1, agent=agents[receiver])
                        print(json.dumps(event, allow_nan=False), file=log, flush=True)
                    if all(done):
                        break
                rewards[:, episode] = rewards[:, episode] / (t + 1) * 24
                if (episode + 1) % 100 == 0 or episode + 1 == args.epochs:
                    print(f"[{output.name}] 回合 {episode + 1}/{args.epochs}，累计步数 {step}", flush=True)
        if center is not None and len(center.latest) < 2:
            print(f"[{output.name}] 本次训练不足以评估其他园区，请增加回合数")
        model.save_to_directory(str(output / "models"), fed=policy is not None)
        np.savez(output / "rewards.npz", rewards=rewards)
        visits = sum(counts.values())
        return dict(visits=visits, **counts, acceptance_rate=counts["accepted"] / max(1, visits),
                    mean_external=external / max(1, visits),
                    last100_reward=float(rewards[:, -100:].sum(axis=0).mean()))
    finally:
        env.close()


def run_group(args: argparse.Namespace, output: Path, group: str, policy: Policy | None) -> dict:
    """每组重置随机源、缓存和网络，保存独立结果并返回汇总行。"""
    torch.set_num_threads(1)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    print(f"[{group}] PID={os.getpid()} 结果目录 {output}", flush=True)
    config = dict(vars(args), group=group, policy=asdict(policy) if policy else None)
    (output / "config.json").write_text(json.dumps(config, default=str, indent=2), encoding="utf-8")
    metrics = train(args, output, policy)
    result = evaluate_training_day(output / "models", args.eval_date, compact_actions=True,
                                   federated=policy is not None, algorithm="IDDPG")
    (output / "evaluation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[{group}] {args.eval_date} 评估日系统成本 {result['system_cost_cny']:.2f} CNY", flush=True)
    fixed_gamma = args.gamma if policy and policy.compensate and not policy.adaptive else None
    return dict(group=group, seed=args.seed, gamma=fixed_gamma, system_cost_cny=result["system_cost_cny"],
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


def run_seed(args: argparse.Namespace) -> Path:
    """为单个随机种子创建独立结果目录，按实验组分配进程。"""
    output = args.output_root / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True)
    policies = {
        "IDDPG": None,
        "Async-FedAvg": Policy(weighting="equal"),
        "Async-Age": Policy(),
        "Async-Rate": Policy(weighting="rate"),
        "Async-Comp": Policy(compensate=True),
        "Async-Comp-Equal": Policy(weighting="equal", compensate=True),
        "Async-AdaptiveComp": Policy(compensate=True, adaptive=True),
        "Async-RelativeRate": Policy(weighting="relative_rate"),
        "A": Policy(weighting="legacy"),
        "B": Policy(weighting="legacy", trial_ratio=args.trial_ratio),
    }
    (output / "config.json").write_text(json.dumps(vars(args), default=str, indent=2), encoding="utf-8")
    jobs = {}
    for group in args.groups:
        sweep = group == "Async-Comp" and args.gammas is not None
        for gamma in args.gammas if sweep else [args.gamma]:
            # 每个系数单独复制配置，避免多进程排队时共用最后一个参数值。
            run_args = argparse.Namespace(**vars(args))
            run_args.gamma = gamma
            name = f"{group}-g{gamma}" if sweep else group
            directory = output / name
            directory.mkdir()
            jobs[name] = (run_args, directory, name, policies[group])
    groups = list(jobs)
    workers = min(args.workers, len(groups))
    rows = {}
    if workers == 1:
        for group in groups:
            rows[group] = run_group(*jobs[group])
            save_summary(output, groups, rows)
        return output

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
    return output


def main() -> None:
    """依次运行各个种子，保留原有单种子配置格式和组间并行方式。"""
    args = parse_args()
    os.chdir(ROOT)
    seeds = args.seeds
    del args.seeds
    for index, seed in enumerate(seeds, 1):
        print(f"[{index}/{len(seeds)}] 随机种子 {seed}", flush=True)
        run_seed(argparse.Namespace(**vars(args), seed=seed))


if __name__ == "__main__":
    main()
