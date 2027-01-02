"""四园区共享主干、C-DDPG、MADDPG 和独立 GRU-DDPG 对比训练。"""

import argparse
import json
import random
import sys
from collections import deque
from contextlib import closing
from datetime import datetime
from pathlib import Path
from time import monotonic

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if not __package__ and str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from flcore.Env.multi_env import MultiBatteryCoordinator
from flcore.algorithm.DDPG import DDPGAgent
from flcore.algorithm.storage_actions import StorageLimits
from flcore.algorithm.MADDPG import MADDPG
from flcore.train.train_common import (
    Presets, default_presets, flatten_actions, flatten_obs, infer_dims,
    list_by_agents, load_series_split, save_action_config,
)
from single_run.gru_ddpg import GRUDDPG


ALGORITHMS = ("CentralizedActor", "MADDPG", "IndependentGRU", "C-DDPG")
RESULT_ROOT = ROOT / "result" / "CentralizedActor"


def algorithm_name(value: str) -> str:
    """统一命令行算法名，兼容单园区入口的 GRU-DDPG 写法。"""
    if value.lower() in ("gru", "gru-ddpg"):
        return "IndependentGRU"
    if value.lower() in ("cddpg", "centralizedddpg"):
        return "C-DDPG"
    return next((name for name in ALGORITHMS if name.lower() == value.lower()), value)


def parse_args() -> argparse.Namespace:
    """读取训练参数，校验回合长度、随机种子和回放容量。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", "--algo", type=algorithm_name, choices=ALGORITHMS,
                        dest="algorithms", nargs="+", action="extend",
                        help="可多选或重复指定，默认依次运行全部算法")
    parser.add_argument("--epochs", "--episodes", "-e", type=int, default=1000)
    parser.add_argument("--train-date", default="2019-01-01", help="连续训练起始日期 YYYY-MM-DD")
    parser.add_argument("--train-days", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, help="单个训练进程的 PyTorch CPU 线程数")
    parser.add_argument("--sequence-length", "--seq-len", type=int, default=8,
                        help="各 GRU 模型共用的历史步数")
    parser.add_argument("--gating", action=argparse.BooleanOptionalAction, default=True,
                        help="CentralizedActor 默认使用自适应残差门控")
    parser.add_argument("--layer-norm", action=argparse.BooleanOptionalAction, default=True,
                        help="默认归一化两路特征，--no-layer-norm 关闭归一化")
    parser.add_argument("--global-context", action=argparse.BooleanOptionalAction, default=True,
                        help="CentralizedActor 默认使用跨园区平均特征，--no-global-context 恢复本地特征")
    parser.add_argument("--shared-policy", action=argparse.BooleanOptionalAction, default=True,
                        help="默认共享归一化与门控并只用全局 Q，--no-shared-policy 恢复旧版分层优化")
    storage = parser.add_mutually_exclusive_group()
    storage.add_argument("--storage-clip", action="store_true",
                         help="仅裁剪越界储能指令，Actor 更新时使用直通梯度")
    storage.add_argument("--storage-mapping", action=argparse.BooleanOptionalAction, default=None,
                        help="CentralizedActor 纯全局模式默认映射储能动作，关闭可复现 V5")
    parser.add_argument("--rated-hydrogen-action", action="store_true",
                        help="氢储能按额定功率执行，开启映射时自动启用，适用于本次所有算法")
    parser.add_argument("--eta-el", type=float, default=0.80, help="园区4电解槽制氢效率")
    parser.add_argument("--eta-fc-e", type=float, default=0.75,
                        help="园区4燃料电池发电效率，余热效率为 0.90 减去该值")
    parser.add_argument("--gate-projection", action=argparse.BooleanOptionalAction,
                        help="仅旧版使用，默认按园区投影冲突的门控梯度")
    parser.add_argument("--gate-global-weight", type=float,
                        help="门控全局 Q 权重，范围 [0, 1]，设为 0 恢复纯本地门控")
    parser.add_argument("--batch-size", type=int, default=default_presets().algo_kwargs["batch_size"])
    parser.add_argument("--output", type=Path, help="指定新实验目录，默认按时间戳建目录")
    args = parser.parse_args()
    if args.threads is not None and args.threads < 1:
        parser.error("--threads 必须为正整数")
    args.algorithms = list(dict.fromkeys(args.algorithms or ALGORITHMS))
    if "C-DDPG" in args.algorithms:
        args.rated_hydrogen_action = True
        if "CentralizedActor" not in args.algorithms:
            if args.storage_mapping or args.storage_clip:
                parser.error("C-DDPG 基线保留储能越界处罚，不支持储能映射或裁剪")
            args.gating = args.layer_norm = args.global_context = False
    if not 0 < args.eta_el <= 1:
        parser.error("--eta-el 必须在 (0, 1] 内")
    if not 0 < args.eta_fc_e <= 0.80:
        parser.error("--eta-fc-e 必须在 (0, 0.80] 内")
    # 园区4燃料电池总效率固定为 90%，默认发电 75%、余热回收 15%。
    args.eta_fc_heat = round(0.90 - args.eta_fc_e, 12)
    if args.storage_mapping is None:
        args.storage_mapping = not args.storage_clip and args.shared_policy and "CentralizedActor" in args.algorithms
    if args.storage_clip and "CentralizedActor" not in args.algorithms:
        parser.error("--storage-clip 仅适用于 CentralizedActor")
    if args.storage_mapping or args.storage_clip:
        args.rated_hydrogen_action = True
    if args.shared_policy and (args.gate_projection is not None or args.gate_global_weight is not None):
        parser.error("门控梯度投影和混合权重仅适用于 --no-shared-policy")
    if args.gate_global_weight is None:
        args.gate_global_weight = 0.3
    if args.gate_projection is None:
        args.gate_projection = True
    if not 0 <= args.gate_global_weight <= 1:
        parser.error("--gate-global-weight 必须在 [0, 1] 内")
    if not args.gating or args.shared_policy:
        args.gate_global_weight = 0.0
        args.gate_projection = False
    if min(args.epochs, args.train_days, args.sequence_length, args.batch_size) < 1:
        parser.error("轮数、天数、序列长度和批量大小都必须为正数")
    if not 0 <= args.seed < 2**32:
        parser.error("随机种子必须在 0 到 2^32-1 之间")
    if args.batch_size > default_presets().algo_kwargs["buffer_size"]:
        parser.error("批量大小超过回放池容量")
    if args.epochs * args.train_days * 24 < args.batch_size:
        parser.error("总步数不足一个训练批次，请增加轮数或减小 --batch-size")
    return args


def format_duration(seconds: float) -> str:
    """按时分秒显示耗时，超过一天时小时数继续累加。"""
    minutes, seconds_left = divmod(round(seconds), 60)
    hours, minutes_left = divmod(minutes, 60)
    return f"{hours:02d}:{minutes_left:02d}:{seconds_left:02d}"


def train_one(
    algorithm: str, env: MultiBatteryCoordinator, presets: Presets,
    args: argparse.Namespace, directory: Path,
) -> np.ndarray:
    """在同一四园区环境配置下训练指定算法，保存权重并返回 [园区, 回合] 日均奖励。

    各算法使用相同的预热、探索衰减和更新频率。历史窗口仅在当前回合内滚动，
    首帧重复填充，避免把上一回合末尾的状态带入新回合。
    """
    obs_dims, action_dims, bounds, agents = infer_dims(env)
    for i, name in enumerate(agents):
        env.action_spaces[name].seed(args.seed + i)
    params = presets.algo_kwargs
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    joint = algorithm in ("CentralizedActor", "C-DDPG")
    if joint:
        splits = np.cumsum(action_dims)[:-1]
    if algorithm == "C-DDPG":
        shared = DDPGAgent(sum(obs_dims), sum(action_dims), obs_dims=obs_dims,
                           action_dims=action_dims, joint_gru=True, **params)
    elif algorithm == "CentralizedActor":
        limits = None
        if args.storage_mapping or args.storage_clip:
            limits = [StorageLimits.from_env(env.envs[a], clip=args.storage_clip) for a in agents]
        shared = DDPGAgent(sum(obs_dims), sum(action_dims), obs_dims=obs_dims,
                           action_dims=action_dims, use_gating=args.gating,
                           use_layer_norm=args.layer_norm,
                           gate_global_weight=args.gate_global_weight,
                           gate_projection=args.gate_projection, global_context=args.global_context,
                           shared_policy=args.shared_policy, storage_limits=limits, **params)
    elif algorithm == "MADDPG":
        # 沿用 train_maddpg 的市场价格共享设定，不做联邦聚合。
        multi = MADDPG(obs_dims, action_dims, bounds, shared_obs_indices=[-2], **params)
    elif algorithm == "IndependentGRU":
        local = [
            GRUDDPG(obs_dim, action_dim, device, sequence_length=args.sequence_length, **params)
            for obs_dim, action_dim in zip(obs_dims, action_dims)
        ]
    else:
        raise ValueError(f"未知算法 {algorithm}")

    directory.mkdir()
    save_action_config(directory, env)
    rewards = np.zeros((len(agents), args.epochs), dtype=np.float32)
    costs = np.zeros_like(rewards, dtype=np.float64)
    gate_episodes: list[int] = []
    gate_history: list[np.ndarray] = []
    steps = 0
    print(f"开始训练 {algorithm}，设备 {device}，输出目录 {directory}", flush=True)
    started = monotonic()
    durations: deque[float] = deque(maxlen=50)
    for episode in range(args.epochs):
        episode_start = monotonic()
        # 预热和回放池未满时没有完整的梯度更新，计入均值会明显低估剩余时间。
        full_update = steps >= max(args.batch_size, presets.noise_warmup_steps)
        obs_dict, _ = env.reset()
        obs = list_by_agents(obs_dict, agents)
        if joint:
            window = np.repeat(flatten_obs(obs)[None, :], args.sequence_length, axis=0)
            gate_steps: list[torch.Tensor] = []
        elif algorithm == "IndependentGRU":
            histories = [deque([frame], maxlen=args.sequence_length) for frame in obs]

        for t in range(env.T):
            noise = 0.3 * (1 - steps / max(1, args.epochs * env.T - 1))
            if steps < presets.noise_warmup_steps:
                actions = [env.action_spaces[name].sample() for name in agents]
                if algorithm == "CentralizedActor" and shared.storage_limits is not None:
                    actions = np.split(shared.map_exploration(window, flatten_actions(actions)), splits)
            elif joint:
                actions = np.split(shared.select_action(window, noise_scale=noise), splits)
                if algorithm == "CentralizedActor" and args.gating:
                    # 只统计实际调用策略的时刻，随机预热没有对应的门值。
                    gate_steps.append(torch.stack(shared.actor.last_gates))
            elif algorithm == "MADDPG":
                actions = multi.select_actions(obs, noise_scale=noise)
            else:
                actions = [model.act(history, noise) for model, history in zip(local, histories)]

            following, reward_dict, terminated, truncated, infos = env.step(dict(zip(agents, actions)))
            # 单独记录实际运行成本，避免将无效动作处罚和终端残值计入经济性指标。
            costs[:, episode] += [infos[name]["total_cost"] for name in agents]
            next_obs = list_by_agents(following, agents)
            reward = list_by_agents(reward_dict, agents)
            done = [bool(terminated[a] or truncated[a]) for a in agents]

            if joint:
                # 新建窗口，避免后续滚动改变已写入回放池的历史。
                next_window = np.concatenate((window[1:], flatten_obs(next_obs)[None, :]))
                shared.add_to_replay_buffer(window, flatten_actions(actions), reward, next_window, all(done))
                shared.train()
                window = next_window
            elif algorithm == "MADDPG":
                multi.replay.add(flatten_obs(obs), flatten_actions(actions), reward, flatten_obs(next_obs), done)
                multi.update(record_descriptors=False)
            else:
                for i, model in enumerate(local):
                    model.remember(obs[i], actions[i], reward[i], next_obs[i], done[i])
                    model.update()
                    histories[i].append(next_obs[i])

            steps += 1
            rewards[:, episode] += reward
            obs = next_obs
            if all(done):
                break

        rewards[:, episode] *= 24 / (t + 1)
        costs[:, episode] *= 24 / (t + 1)
        if algorithm == "CentralizedActor" and gate_steps:
            gate_episodes.append(episode + 1)
            gate_history.append(torch.stack(gate_steps).mean(dim=0).cpu().numpy())
        now = monotonic()
        if full_update:
            durations.append(now - episode_start)
        done_epochs = episode + 1
        remaining = args.epochs - done_epochs
        eta = "预热中"
        if not remaining:
            eta = "00:00:00"
        elif durations:
            eta = format_duration(remaining * sum(durations) / len(durations))
        print(f"{algorithm} {done_epochs}/{args.epochs} ({done_epochs / args.epochs:.1%}) "
              f"日均总奖励 {rewards[:, episode].sum():.4f} "
              f"已用 {format_duration(now - started)} 预计剩余 {eta}", flush=True)

    models = directory / "models"
    if joint:
        shared.save(str(models))
        if gate_history:
            # 逐特征均值为 [园区, 有策略动作的回合, 特征]，回合号从 1 开始。
            features = np.stack(gate_history, axis=1)
            np.savez(directory / "gates.npz", episodes=gate_episodes, agents=agents,
                     feature_mean=features, gate_mean=features.mean(axis=-1))
    elif algorithm == "MADDPG":
        multi.save_to_directory(str(models), fed=False)
    else:
        models.mkdir()
        for i, model in enumerate(local):
            torch.save(model.actor.state_dict(), models / f"False_actor_{i}.pth")
            torch.save(model.critic.state_dict(), models / f"False_critic_{i}.pth")
    np.savez(directory / "rewards.npz", rewards=rewards)
    np.savez(directory / "costs.npz", costs=costs)
    return rewards


def main() -> None:
    """按同一数据区间和种子依次训练各组，保留逐组结果及绘图汇总文件。"""
    args = parse_args()
    if args.threads is not None:
        torch.set_num_threads(args.threads)
    elif not torch.cuda.is_available():
        # 小型 GRU 和 MLP 频繁交替更新，限制 CPU 线程以减少并行调度开销。
        torch.set_num_threads(min(4, torch.get_num_threads()))
    presets = default_presets()
    presets.env_kwargs["per_agent_kwargs"]["agent_3"].update(
        eta_el=args.eta_el, eta_fc_e=args.eta_fc_e, eta_fc_heat=args.eta_fc_heat,
    )
    presets.env_kwargs["rated_hydrogen_action"] = args.rated_hydrogen_action
    presets.algo_kwargs["batch_size"] = args.batch_size
    data = ROOT / "data" / "IES_data"
    series, *_ = load_series_split(
        data / "G_demand.csv", data / "H_demand.csv", train_days=args.train_days,
        test_days=0, train_start_date=args.train_date,
    )
    output = args.output or RESULT_ROOT / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True, exist_ok=False)
    config = {**vars(args), "output": str(output),
              "algo_kwargs": presets.algo_kwargs, "noise_warmup_steps": presets.noise_warmup_steps}
    (output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    results = {}
    for name in args.algorithms:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        with closing(MultiBatteryCoordinator(series, **presets.env_kwargs)) as env:
            results[name] = train_one(name, env, presets, args, output / name)
        np.savez(output / "result_arrays.npz", **results)

    if args.output is None:
        # 现有 plot_epresult.py 从固定路径读取最近一次完整运行的曲线。
        np.savez(RESULT_ROOT / "result_arrays.npz", **results)
    print(f"训练完成，结果保存在 {output}")


if __name__ == "__main__":
    main()
