"""从项目根目录运行 python single_run/train_gru.py。"""
import argparse
import csv
import json
import sys
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(ROOT))

from data.load_data import load_ITE_data
from flcore.train.train_common import default_presets
from single_run.gru_ddpg import GRUDDPG
from single_run.single_env import SingleParkEnv


def rollout(env: SingleParkEnv, model: GRUDDPG, warmup: int, train: bool) -> tuple[float, list[dict]]:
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
            records.append(dict(hour=t, reward=reward, **controls, **info))
        total += reward
        obs = next_obs
        if done or truncated:
            break
    return total * 24 / (t + 1), records


def main() -> None:
    """按连续整日划分数据，保存最终权重、日均奖励曲线与独立测试日调度。"""
    parser = argparse.ArgumentParser(description="单园区 GRU-DDPG 训练")
    parser.add_argument("--park", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--episodes", "--epochs", "-e", type=int, default=1000)
    parser.add_argument("--train-days", type=int, default=7)
    parser.add_argument("--test-days", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if min(args.episodes, args.train_days, args.test_days) < 1:
        parser.error("回合数与训练、测试天数必须为正")
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device:{device}")
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    data_dir = ROOT / "data/IES_data"
    series = load_ITE_data(data_dir / "G_demand.csv", data_dir / "H_demand.csv")[args.park - 1]
    split = args.train_days * 24
    end = split + args.test_days * 24
    if end > len(series["P"]):
        parser.error("训练和测试总天数超过可用数据")
    train = {k: v[:split] for k, v in series.items()}
    test = {k: v[split:end] for k, v in series.items()}
    scales = {k + "_scale": max(1., float(np.percentile(train[k], 99)))
              for k in ("G_L", "H_L", "R", "P")}
    env = SingleParkEnv(args.park, train, scales)
    env.action_space.seed(args.seed)
    test_env = SingleParkEnv(args.park, test, scales)
    presets = default_presets()
    params = dict(presets.algo_kwargs, sequence_length=8)
    model = GRUDDPG(env.observation_space.shape[0], len(env.action_names), device, **params)
    # 短回合也要保留策略控制时段，避免整轮都在随机采样。
    warmup = min(presets.noise_warmup_steps, split // 2)
    rewards = []
    for ep in range(args.episodes):
        reward, _ = rollout(env, model, warmup, True)
        rewards.append(reward)
        print(f"园区 {args.park} | {ep + 1}/{args.episodes} | 日均奖励 {reward:.4f} | 更新 {model.updates}", flush=True)
    if not model.updates:
        parser.error("样本不足以更新模型，请增加回合数或训练天数")
    test_reward, records = rollout(test_env, model, 0, False)
    output = ROOT / "result/single_contribution" / f"park{args.park}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    output.mkdir(parents=True)
    config = dict(vars(args), **params, warmup=warmup, update_interval=2, updates=model.updates,
                  actor_type="GRU", critic_type="MLP",
                  scales=scales, actions=env.action_names, obs_dim=env.observation_space.shape[0],
                  device=str(device), test_daily_reward=test_reward)
    (output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf8")
    torch.save(model.actor.state_dict(), output / "actor.pth")
    torch.save(model.critic.state_dict(), output / "critic.pth")
    np.savez(output / "rewards.npz", rewards=rewards, test_rewards=[test_reward])
    with (output / "test_dispatch.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    print(f"测试日均奖励 {test_reward:.4f}，结果保存至 {output}")


if __name__ == "__main__":
    main()
