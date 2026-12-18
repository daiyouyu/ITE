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
from single_run.gru_ddpg import GRUDDPG, RecurrentDDPG
from single_run.lstm_ddpg import LSTMDDPG
from single_run.single_env import SingleParkEnv


def select_day(series: dict[str, np.ndarray], date: str) -> dict[str, np.ndarray]:
    """按自然日提取 00 至 23 时的观测，拒绝缺时、重复或无效数据。"""
    try:
        day = datetime.strptime(date, "%Y-%m-%d")
    except ValueError as exc:
        raise ValueError(f"日期 {date} 无效，请使用 YYYY-MM-DD") from exc
    times = series["datetime"]
    mask = times.astype("datetime64[D]") == np.datetime64(day, "D")
    expected = np.datetime64(day, "h") + np.arange(24)
    if not np.array_equal(times[mask], expected):
        raise ValueError(f"{date} 缺少完整的 24 小时数据，可用范围 {times[0]} 至 {times[-1]}")
    result = {key: values[mask] for key, values in series.items()}
    for key, values in result.items():
        if not np.isfinite(values).all():
            raise ValueError(f"{date} 的 {key} 存在无效数据")
    return result


def rollout(env: SingleParkEnv, model: RecurrentDDPG | SingleDDPG, warmup: int, train: bool) -> tuple[float, list[dict]]:
    """训练时按小时探索并每两步更新，测试时返回无噪声逐时记录和日均奖励。"""
    obs, _ = env.reset()
    history = deque(maxlen=model.length)
    total = 0.
    records = []
    for t in range(env.episode_len):
        history.append(obs)
        if train and t < warmup:
            action = env.action_space.sample()
        else:
            noise = max(.05, .3 * (1 - t / env.episode_len)) if train else 0.
            action = model.act(history, noise)
        next_obs, reward, done, truncated, info = env.step(action)
        if train:
            model.remember(obs, action, reward, next_obs, done or truncated)
            if (t + 1) % 2 == 0:
                model.update()
        else:
            controls = dict(zip(env.action_names, action))
            records.append(dict(datetime=str(env.series["datetime"][t]), hour=t, reward=reward, **controls, **info))
        total += reward
        obs = next_obs
        if done or truncated:
            break
    return total * 24 / (t + 1), records


def main() -> None:
    """按指定日期进行单日训练，保存权重、奖励及测试日调度。"""
    parser = argparse.ArgumentParser(description="单园区单日训练")
    parser.add_argument("--park", type=int, choices=range(1, 5), default=1)
    parser.add_argument(
        "--algo",
        nargs="+",
        action="extend",
        choices=["GRU-DDPG", "LSTM-DDPG", "DDPG"],
        help="可选多个算法并行训练，默认 GRU-DDPG",
    )
    parser.add_argument("--episodes", "--epochs", "-e", type=int, default=1000)
    parser.add_argument("--workers", "-w", type=int, default=2)
    parser.add_argument("--train-date", type=str, default="2019-01-01")
    parser.add_argument("--test-date", type=str, default="2019-01-01")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-root", type=Path, default=ROOT / "result/single_contribution")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers 必须为正整数")
    args.output_root = args.output_root.resolve()
    algorithms = list(dict.fromkeys(args.algo or ["GRU-DDPG"]))
    batch_size = default_presets().algo_kwargs["batch_size"]
    if args.episodes * 24 < batch_size:
        parser.error(f"批量大小为 {batch_size}，单日训练至少需要 {(batch_size + 23) // 24} 回合")
    data_dir = ROOT / "data/IES_data"
    series = load_ITE_data(data_dir / "G_demand.csv", data_dir / "H_demand.csv")[args.park - 1]
    try:
        train = select_day(series, args.train_date)
        test = select_day(series, args.test_date)
    except ValueError as exc:
        parser.error(str(exc))
    print(f"{', '.join(algorithms)} | 训练日 {args.train_date} | 测试日 {args.test_date}", flush=True)
    if np.array_equal(train["datetime"], test["datetime"]):
        print("训练与测试使用同一天，测试奖励为样本内评估。")

    # 同一批实验共用时间戳，只有父进程负责提交汇总文件。
    output = args.output_root / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True)
    args.evaluation_start_hour = int(series["datetime"].searchsorted(test["datetime"][0]))
    args.algo = algorithms
    save_json(output / "config.json", vars(args))
    workers = min(args.workers, len(algorithms))
    threads = min(4, max(1, (os.cpu_count() or 1) // workers))
    jobs = {}
    for name in algorithms:
        directory = output / name
        directory.mkdir()
        job = argparse.Namespace(**{**vars(args), "algo": name})
        jobs[name] = (job, train, test, threads, directory)

    rows = {}
    if workers == 1:
        for name, job in jobs.items():
            rows[name] = train_one(*job)
            save_summary(output, algorithms, rows)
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
            save_summary(output, algorithms, rows)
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
    print(f"[{args.algo}] PID={os.getpid()} 设备 {device} 结果目录 {output}", flush=True)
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
    if args.algo == "DDPG":
        model = SingleDDPG(obs_dim, action_dim, device=str(device), **params)
    else:
        algorithm = {"GRU-DDPG": GRUDDPG, "LSTM-DDPG": LSTMDDPG}[args.algo]
        model = algorithm(obs_dim, action_dim, device, sequence_length=8, **params)
    # 单日训练保留后半天由策略控制，避免整个回合只采集随机动作。
    warmup = min(presets.noise_warmup_steps, env.episode_len // 2)
    agent = f"agent_{args.park - 1}"
    save_json(output / "actions.json", {
        "actions": {agent: env.action_names},
        "observation_scales": {key.removesuffix("_scale"): value for key, value in scales.items()},
    })
    # 与 chinese_run 一致，第一维为园区，第二维为训练回合。
    rewards = np.empty((1, args.episodes), dtype=np.float32)
    for ep in range(1, args.episodes + 1):
        reward, _ = rollout(env, model, warmup, True)
        rewards[0, ep - 1] = reward
        if ep % 100 == 0 or ep == args.episodes:
            count = min(ep, 100)
            average = float(rewards[0, ep - count:ep].mean())
            print(f"[{args.algo}] 回合 {ep}/{args.episodes}，累计步数 {ep * env.episode_len}，"
                  f"日奖励 {reward:.4f}，近 {count} 回合平均奖励 {average:.4f}", flush=True)
    if not model.updates:
        raise RuntimeError("样本不足以更新模型，请增加回合数")
    test_reward, records = rollout(test_env, model, 0, False)
    config = dict(vars(args), **params, warmup=warmup, update_interval=2, updates=model.updates,
                  sequence_length=model.length, actor_type=args.algo.split("-")[0] if args.algo != "DDPG" else "MLP",
                  critic_type="MLP",
                  scales=scales, actions=env.action_names, obs_dim=env.observation_space.shape[0],
                  device=str(device), test_daily_reward=test_reward)
    save_json(output / "config.json", config)
    models = output / "models"
    models.mkdir()
    if isinstance(model, SingleDDPG):
        model.save(str(models))
    else:
        torch.save(model.actor.state_dict(), models / "actor.pth")
        torch.save(model.critic.state_dict(), models / "critic.pth")
    np.savez(output / "rewards.npz", rewards=rewards, test_rewards=[test_reward])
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
    print(f"[{args.algo}] {args.test_date} 评估日系统成本 {cost:.2f} CNY，"
          f"碳成本 {carbon:.2f} CNY，测试奖励 {test_reward:.4f}", flush=True)
    return dict(group=args.algo, seed=args.seed, system_cost_cny=cost, carbon_cost_cny=carbon,
                last100_reward=float(rewards[0, -100:].mean()), test_daily_reward=test_reward,
                **{agent: cost})


if __name__ == "__main__":
    main()
