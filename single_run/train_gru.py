"""从项目根目录运行 python single_run/train_gru.py。"""
import argparse
import csv
import json
import multiprocessing
import os
import random
import sys
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if not __package__ and str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.load_data import load_ITE_data
from flcore.train.train_common import default_presets
from single_run.ddpg import SingleDDPG
from single_run.fusion_gru_ddpg import FusionGRUDDPG
from single_run.gated_fusion_gru_ddpg import GatedFusionGRUDDPG
from single_run.gru_ddpg import GRUDDPG, RecurrentDDPG
from single_run.lstm_ddpg import LSTMDDPG
from single_run.residual_gated_fusion_gru_ddpg import AdaptiveResidualGRUDDPG, ResidualGatedFusionGRUDDPG
from single_run.single_env import SingleParkEnv


def select_day(series: dict[str, np.ndarray], date: str, days: int = 1) -> dict[str, np.ndarray]:
    """从 date 零时起提取 days 个连续自然日，拒绝缺时、重复或无效数据。"""
    if days < 1:
        raise ValueError("天数必须为正整数")
    try:
        day = datetime.strptime(date, "%Y-%m-%d")
    except ValueError as exc:
        raise ValueError(f"日期 {date} 无效，请使用 YYYY-MM-DD") from exc
    times = series["datetime"]
    start = np.datetime64(day, "h")
    hours = days * 24
    if hours > len(times):
        raise ValueError(f"所需 {hours} 小时超过数据长度")
    mask = (times >= start) & (times < start + hours)
    if not np.array_equal(times[mask], start + np.arange(hours)):
        raise ValueError(f"从 {date} 起缺少完整的 {days} 天数据，可用范围 {times[0]} 至 {times[-1]}")
    result = {key: values[mask] for key, values in series.items()}
    for key, values in result.items():
        if not np.isfinite(values).all():
            raise ValueError(f"{date} 的 {key} 存在无效数据")
    return result


FIXED_RESIDUAL = "Residual-Gated-Fusion-GRU-DDPG"
ALGORITHMS = {
    "DDPG": SingleDDPG,
    "GRU-DDPG": GRUDDPG,
    "LSTM-DDPG": LSTMDDPG,
    "Fusion-GRU-DDPG": FusionGRUDDPG,
    "Gated-Fusion-GRU-DDPG": GatedFusionGRUDDPG,
    FIXED_RESIDUAL: ResidualGatedFusionGRUDDPG,
    "Adaptive-Residual-GRU-DDPG": AdaptiveResidualGRUDDPG,
}
WARMUP_STEPS = 500
NOISE_START = 0.3
NOISE_END = 0.02
EVAL_INTERVAL = 100


def rollout(env: SingleParkEnv, model: RecurrentDDPG, *, train: bool,
            steps_before: int = 0, noise: float = 0.) -> tuple[float, list[dict]]:
    """steps_before 只统计已完成训练步，评估不采样随机动作、不写回放、不更新。"""
    obs, _ = env.reset()
    history = deque(maxlen=model.length)
    total = 0.
    records = []
    for t in range(env.episode_len):
        history.append(obs)
        if train and steps_before + t < WARMUP_STEPS:
            action = env.action_space.sample()
        else:
            action = model.act(history, noise if train else 0.)
        next_obs, reward, done, truncated, info = env.step(action)
        if train:
            model.remember(obs, action, reward, next_obs, done or truncated)
            if (t + 1) % 2 == 0:
                model.update()
        else:
            controls = dict(zip(env.action_names, action))
            if isinstance(model, (GatedFusionGRUDDPG, ResidualGatedFusionGRUDDPG)):
                # 仅记录评估动作对应的门值，不将诊断数据写入训练观测或回放。
                gate = model.actor.last_gate
                if gate is None:
                    raise RuntimeError("评估时未获取到门控权重")
                controls["history_gate_mean"] = gate.mean().item()
                if isinstance(model, ResidualGatedFusionGRUDDPG):
                    # 当前分支没有互补门，记录历史分支实际倍率及通道间的差异。
                    scale = 1.0 + model.actor.alpha * (2.0 * gate - 1.0)
                    controls["history_scale_mean"] = scale.mean().item()
                    controls["history_scale_std"] = scale.std(unbiased=False).item()
                else:
                    controls["current_gate_mean"] = 1.0 - controls["history_gate_mean"]
            records.append(dict(datetime=str(env.series["datetime"][t]), hour=t, reward=reward, **controls, **info))
        total += reward
        obs = next_obs
        if done or truncated:
            break
    return total * 24 / (t + 1), records


def main() -> None:
    """按指定起始日期连续多日训练，保存权重、奖励及测试日调度。"""
    parser = argparse.ArgumentParser(description="单园区连续多日训练")
    parser.add_argument("--park", choices=["1", "2", "3", "4", "single"], default="single",
                        help="single 使用园区 1 数据和设备，额外配置园区 4 的氢储能")
    parser.add_argument(
        "--algo",
        nargs="+",
        action="extend",
        choices=ALGORITHMS,
        help="可选多个算法并行训练，默认 GRU-DDPG",
    )
    parser.add_argument("--episodes", "--epochs", "-e", type=int, default=1000)
    parser.add_argument("--workers", "-w", type=int, default=2)
    parser.add_argument("--train-date", type=str, default="2019-01-01")
    parser.add_argument("--train-days", type=int, default=7, help="每回合连续训练天数，默认 7 天")
    parser.add_argument("--test-date", type=str, default="2019-01-01")
    parser.add_argument("--seeds", "--seed", nargs="+", type=int, default=[0],
                        help="各算法共用的随机种子，默认 0 1 2 3 4")
    parser.add_argument("--output-root", type=Path, default=ROOT / "result/single_contribution")
    parser.add_argument("--alphas", "--alpha", type=float, nargs="+",
                        help="固定残差模型的调制系数，可同时比较多个 [0,1] 内的数值，默认 0.5")
    args = parser.parse_args()
    if args.park != "single":
        args.park = int(args.park)
    args.data_park = 1 if args.park == "single" else args.park
    if args.workers < 1:
        parser.error("--workers 必须为正整数")
    args.seeds = list(dict.fromkeys(args.seeds))
    if any(not 0 <= seed < 2**32 for seed in args.seeds):
        parser.error("随机种子须在 0 至 2^32-1 之间")
    args.output_root = args.output_root.resolve()
    algorithms = list(dict.fromkeys(args.algo or ["GRU-DDPG"]))
    if args.alphas and FIXED_RESIDUAL not in algorithms:
        parser.error("--alphas 仅适用于 Residual-Gated-Fusion-GRU-DDPG")
    if args.alphas and any(not 0 <= value <= 1 for value in args.alphas):
        parser.error("残差调制系数必须在 [0,1] 内")
    # 仅展开固定系数对照组，其他算法每个种子只训练一次。
    variants = []
    for name in algorithms:
        if name == FIXED_RESIDUAL:
            for value in dict.fromkeys(args.alphas or [0.5]):
                label = f"{name}-alpha{value}" if args.alphas else name
                variants.append((label, name, value))
        else:
            variants.append((name, name, None))
    batch_size = default_presets().algo_kwargs["batch_size"]
    if args.train_days < 1:
        parser.error("--train-days 必须为正整数")
    args.train_hours = args.train_days * 24
    if args.episodes * args.train_hours < batch_size:
        minimum = (batch_size + args.train_hours - 1) // args.train_hours
        parser.error(f"批量大小为 {batch_size}，至少需要 {minimum} 回合")
    data_dir = ROOT / "data/IES_data"
    series = load_ITE_data(data_dir / "G_demand.csv", data_dir / "H_demand.csv")[args.data_park - 1]
    try:
        train = select_day(series, args.train_date, args.train_days)
        test = select_day(series, args.test_date)
    except ValueError as exc:
        parser.error(str(exc))
    args.train_end_date = str(train["datetime"][-1])[:10]
    print(f"{', '.join(algorithms)} | 训练 {args.train_date} 至 {args.train_end_date} "
          f"({args.train_hours} 小时/回合) | 测试日 {args.test_date}", flush=True)
    if test["datetime"][0] in train["datetime"]:
        print("测试日位于训练期内，测试奖励为样本内评估。", flush=True)

    # 同一批实验共用时间戳，只有父进程负责提交汇总文件。
    output = args.output_root / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True)
    args.evaluation_start_hour = int(series["datetime"].searchsorted(test["datetime"][0]))
    args.algo = algorithms
    save_json(output / "config.json", vars(args))
    workers = min(args.workers, len(variants) * len(args.seeds))
    threads = min(4, max(1, (os.cpu_count() or 1) // workers))
    jobs = {}
    for seed in args.seeds:
        for label, name, alpha in variants:
            directory = output / f"seed_{seed}" / label
            directory.mkdir(parents=True)
            job = argparse.Namespace(**{**vars(args), "algo": name, "seed": seed, "fixed_alpha": alpha})
            jobs[f"seed_{seed}/{label}"] = (job, train, test, threads, directory)

    rows = {}
    if workers == 1:
        for name, job in jobs.items():
            rows[name] = train_one(*job)
            save_summary(output, list(jobs), rows)
        return

    failures = {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        tasks = {pool.submit(train_one, *job): name for name, job in jobs.items()}
        for future in as_completed(tasks):
            name = tasks[future]
            try:
                rows[name] = future.result()
            except Exception as exc:
                # 保留其他进程的成功结果，等待全部任务结束后再向调用方报告失败。
                failures[name] = exc
                print(f"[{name}] 训练或评估失败 {exc}", file=sys.stderr, flush=True)
                continue
            save_summary(output, list(jobs), rows)
    if failures:
        raise RuntimeError(f"以下算法运行失败 {', '.join(failures)}") from next(iter(failures.values()))


def save_summary(output: Path, groups: list[str], rows: dict[str, dict]) -> None:
    """主进程按命令行顺序汇总已完成算法，原子替换以免读取到半份文件。"""
    temporary = output / "summary.csv.tmp"
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(next(iter(rows.values()))))
        writer.writeheader()
        writer.writerows(rows[name] for name in groups if name in rows)
    temporary.replace(output / "summary.csv")


def save_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, default=str, ensure_ascii=False, indent=2), encoding="utf-8")


def train_one(args: argparse.Namespace, train: dict[str, np.ndarray],
              test: dict[str, np.ndarray], threads: int, output: Path) -> dict:
    """在独立算法目录保存单园区训练和评估结果，返回本组的汇总行。"""
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[{output.name} seed={args.seed}] PID={os.getpid()} 设备 {device} 结果目录 {output}", flush=True)
    if device.type == "cpu":
        torch.set_num_threads(min(threads, torch.get_num_threads()))
    scales = {k + "_scale": max(1., float(np.percentile(train[k], 99)))
              for k in ("G_L", "H_L", "R", "P")}
    env = SingleParkEnv(args.park, train, scales)
    env.action_space.seed(args.seed)
    test_env = SingleParkEnv(args.park, test, scales)
    presets = default_presets()
    params = presets.algo_kwargs.copy()
    obs_dim, action_dim = env.observation_space.shape[0], len(env.action_names)
    algorithm = ALGORITHMS[args.algo]
    length = 1 if args.algo == "DDPG" else 8
    model = algorithm(obs_dim, action_dim, device, sequence_length=length, **params)
    if args.fixed_alpha is not None:
        # 固定系数不属于优化参数，在线和目标策略必须显式使用同一数值。
        model.actor.alpha = model.target_actor.alpha = args.fixed_alpha
    agent = "single" if args.park == "single" else f"agent_{args.park - 1}"
    save_json(output / "actions.json", {
        "actions": {agent: env.action_names},
        "observation_scales": {key.removesuffix("_scale"): value for key, value in scales.items()},
    })
    # 与 chinese_run 一致，第一维为园区，第二维为训练回合。
    rewards = np.empty((1, args.episodes), dtype=np.float32)
    eval_episodes = []
    eval_rewards = []
    # 预热只影响动作来源，跨回合累计，首个策略回合从 0.3 开始线性衰减。
    first_policy_ep = WARMUP_STEPS // env.episode_len + 1
    for ep in range(1, args.episodes + 1):
        progress = max(0, ep - first_policy_ep) / max(1, args.episodes - first_policy_ep)
        noise = NOISE_START + (NOISE_END - NOISE_START) * progress
        reward, _ = rollout(env, model, train=True, steps_before=(ep - 1) * env.episode_len, noise=noise)
        rewards[0, ep - 1] = reward
        if ep % EVAL_INTERVAL == 0 or ep == args.episodes:
            test_reward, records = rollout(test_env, model, train=False)
            eval_episodes.append(ep)
            eval_rewards.append(test_reward)
            count = min(ep, 100)
            average = float(rewards[0, ep - count:ep].mean())
            print(f"[{output.name} seed={args.seed}] 回合 {ep}/{args.episodes}，累计步数 {ep * env.episode_len}，"
                  f"日均奖励 {reward:.4f}，近 {count} 回合平均奖励 {average:.4f}，"
                  f"无噪声评估奖励 {test_reward:.4f}", flush=True)
    config = dict(vars(args), **params, warmup_steps=WARMUP_STEPS, update_interval=2, updates=model.updates,
                  noise_start=NOISE_START, noise_end=NOISE_END, eval_interval=EVAL_INTERVAL,
                  sequence_length=model.length,
                  actor_type="MLP" if args.algo == "DDPG" else args.algo.removesuffix("-DDPG"),
                  critic_type="MLP",
                  scales=scales, actions=env.action_names, obs_dim=env.observation_space.shape[0],
                  device=str(device), test_daily_reward=test_reward)
    if isinstance(model, AdaptiveResidualGRUDDPG):
        alpha = model.actor.alpha.detach().cpu().numpy()
        config["residual_alpha"] = alpha.tolist()
        config["alpha_mean"] = float(alpha.mean())
        config["alpha_std"] = float(alpha.std())
    elif isinstance(model, ResidualGatedFusionGRUDDPG):
        config["residual_alpha"] = model.actor.alpha
    save_json(output / "config.json", config)
    models = output / "models"
    models.mkdir()
    torch.save(model.actor.state_dict(), models / "actor.pth")
    torch.save(model.critic.state_dict(), models / "critic.pth")
    np.savez(output / "rewards.npz", rewards=rewards, train_rewards=rewards,
             eval_episodes=eval_episodes, eval_rewards=np.asarray([eval_rewards]), test_rewards=[test_reward])
    with (output / "test_dispatch.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    # 成本直接按逐时物理结算累加，避免把奖励中的动作处罚和期末残值算入成本。
    cost = sum(float(row["total_cost"]) for row in records)
    carbon = sum(float(row["co2_cost"]) for row in records)
    save_json(output / "evaluation.json", {
        "evaluation_start_hour": args.evaluation_start_hour,
        "evaluation_date": args.test_date,
        "evaluation_hours": len(records),
        "park_costs_cny": {agent: cost},
        "park_carbon_costs_cny": {agent: carbon},
        "system_cost_cny": cost,
        "system_carbon_cost_cny": carbon,
        "test_daily_reward": test_reward,
    })
    print(f"[{output.name} seed={args.seed}] {args.test_date} 评估日系统成本 {cost:.2f} CNY，"
          f"碳成本 {carbon:.2f} CNY，测试奖励 {test_reward:.4f}", flush=True)
    return dict(group=output.name, seed=args.seed, fixed_alpha=args.fixed_alpha,
                alpha_mean=config.get("alpha_mean"), alpha_std=config.get("alpha_std"), system_cost_cny=cost, carbon_cost_cny=carbon,
                last100_reward=float(rewards[0, -100:].mean()), test_daily_reward=test_reward,
                **{agent: cost})


if __name__ == "__main__":
    main()
