"""运行通信预算下的 ASA 随机基线对照，或按原有设置扫描 K。"""
import argparse
import csv
import json
import os
import random
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from flcore.utils.dispatch_evaluation import evaluate_training_day


BANDWIDTH_METHODS = {
    'ASA': 'nearest',
    'TopK-FedAvg': 'nearest',
    'Random-ASA': 'random',
    'Random-FedAvg': 'random',
}


def measure_payload_sizes(train_days: int, train_date: str) -> tuple[int, int]:
    """用训练环境和 Actor 架构计算摘要与模型的载荷。

    返回单个接收方交换所有候选摘要的最大字节数，以及请求并接收一份
    Actor 主干的字节数。固定实验环境中的园区共享相同的主干结构。
    """
    from flcore.Env.multi_env import MultiBatteryCoordinator
    from flcore.Model import Actor
    from flcore.algorithm.selective_communication import MODEL_REQUEST_BYTES, MODEL_VERSION_BYTES
    from flcore.train.train_common import default_presets, infer_dims, load_series_split

    train_series, _, _, _, _ = load_series_split(
        train_days=train_days, test_days=0, train_start_date=train_date,
    )
    env = MultiBatteryCoordinator(train_series, **default_presets(compact_actions=True).env_kwargs)
    try:
        obs_dims, action_dims, max_actions, _ = infer_dims(env)
    finally:
        env.close()

    actor = Actor(obs_dims[0], action_dims[0], max_actions[0])
    parameters = actor.shared_parameters()
    descriptor_sizes = [dim * parameters[0].element_size() + MODEL_VERSION_BYTES for dim in action_dims]
    # 单轮预算使用接收摘要最多的园区，确保同一个 K 对所有园区都可行。
    descriptor_bytes = sum(descriptor_sizes) - min(descriptor_sizes)
    model_bytes = sum(parameter.numel() * parameter.element_size() for parameter in parameters)
    return descriptor_bytes, MODEL_REQUEST_BYTES + model_bytes


def run_experiment(strategy: str, neighbors: int, seed: int, epochs: int,
                   train_days: int, output: str,
                   train_start_date: str | None = None, *, method: str | None = None,
                   round_budget_bytes: int | None = None) -> dict:
    """在独立进程训练一组配置，并保存通信与训练首日评估结果。

    Args:
        strategy: 邻居选择策略。
        neighbors: 最多接收的其他园区 Actor 数量，不含自身。
        seed: 本组训练的随机种子。
        epochs: 训练轮数。
        train_days: 训练数据天数，默认实验为一天。
        output: 本批实验的输出目录。
        train_start_date: 训练和评估日期。
        method: 带宽对照组名称。为 None 时沿用原有 K 扫描配置。
        round_budget_bytes: 单个接收方的单轮有效载荷预算，单位为字节。

    Returns:
        包含通信字节、末段训练奖励和训练首日成本的画图汇总数据。
    """
    import numpy as np
    import torch
    torch.set_num_threads(1)
    from flcore.train.train_iddpg import train_iddpg
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    compact_actions = method is not None
    directory = Path(output) / f'{method or strategy}_k{neighbors}_seed{seed}'
    directory.mkdir(parents=True, exist_ok=False)
    communication = dict(strategy=strategy, neighbors=neighbors, seed=seed)
    if compact_actions:
        communication.update(
            uniform=method in ('TopK-FedAvg', 'Random-FedAvg'),
            selected_descriptors_only=method == 'Random-ASA',
            round_budget_bytes=round_budget_bytes,
        )
    # 分进程日志避免多组输出交错，异常仍通过 future 传给主进程。
    from contextlib import redirect_stdout, redirect_stderr
    with (directory / 'training.log').open('w', encoding='utf-8') as log:
        with redirect_stdout(log), redirect_stderr(log):
            train_iddpg(epochs, train_days, 0, True, 'DSFA',
                        communication=communication, compact_actions=compact_actions,
                        output_root=str(directory), train_start_date=train_start_date,
                        action_seed=seed)
    records = json.loads((directory / 'communication.json').read_text(encoding='utf-8'))['rounds']
    with np.load(directory / 'rewards.npz') as reward_file:
        rewards = reward_file['rewards' if compact_actions else 'DSFA']
    evaluation = evaluate_training_day(directory / 'models', train_start_date, compact_actions=compact_actions)
    (directory / 'evaluation.json').write_text(
        json.dumps(evaluation, indent=2, ensure_ascii=False), encoding='utf-8'
    )
    total_bytes = sum(record['total_bytes'] for record in records)
    return dict(
        method=method or strategy, strategy=strategy, neighbors=neighbors, seed=seed, epochs=epochs,
        train_days=train_days, train_date=train_start_date, rounds=len(records),
        round_budget_bytes=round_budget_bytes,
        effective_neighbors=max((r['effective_neighbors'] for r in records), default=None),
        descriptor_bytes=sum(r['descriptor_bytes'] for r in records),
        request_bytes=sum(r['request_bytes'] for r in records),
        actor_bytes=sum(r['actor_bytes'] for r in records),
        total_bytes=total_bytes,
        mean_round_total_bytes=total_bytes / len(records) if records else None,
        max_receiver_round_bytes=max(
            (max(r['payload_bytes_by_receiver'].values()) for r in records), default=None,
        ),
        max_asa_descriptor_bytes=max((r['max_asa_descriptor_bytes'] for r in records), default=None),
        max_full_asa_bytes=max((r['max_full_asa_bytes'] for r in records), default=None),
        final_100_episode_reward_per_park=rewards[:, -min(100, rewards.shape[1]):].mean(axis=1).tolist(),
        **evaluation, output=str(directory),
    )


def main() -> None:
    """解析预算和组别，按同一种子运行对照实验并导出逐组统计。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bandwidth-comparison', action='store_true',
                        help='比较 ASA、TopK-FedAvg、Random-ASA 和 Random-FedAvg，默认预算可传一份主干')
    parser.add_argument('--methods', nargs='+', choices=list(BANDWIDTH_METHODS),
                        help='指定要训练的一个或多个算法，同时启用带宽对照模式')
    parser.add_argument('--round-budget-bytes', type=int,
                        help='带宽对照的每个接收方单轮预算。默认按 K 和实际载荷计算')
    parser.add_argument('--strategy', nargs='+', choices=['nearest', 'farthest', 'random'],
                        help='原有 K 扫描的邻居选择策略，默认 nearest')
    parser.add_argument('--neighbors', nargs='+', type=int, choices=[0, 1, 2, 3],
                        help='每轮外部模型数上限。指定字节预算时可由预算进一步收紧')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--seeds', nargs='+', type=int,
                        help='可选：一次运行多个随机种子；指定后覆盖 --seed')
    parser.add_argument('--epochs', type=int, default=8000)
    parser.add_argument('--train-days', type=int, default=1)
    parser.add_argument('--train-date', default='2019-01-01',
                        help='训练和评估日期，默认与 4.2.1 批次一致')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--output-root', type=Path, default=Path('result/communication'),
                        help='批次结果目录的父目录')
    args = parser.parse_args()
    args.bandwidth_comparison = args.bandwidth_comparison or args.methods is not None
    if min(args.epochs, args.train_days, args.workers) <= 0:
        parser.error('epochs、train-days 和 workers 必须为正')
    try:
        datetime.strptime(args.train_date, '%Y-%m-%d')
    except ValueError:
        parser.error('--train-date 必须为 YYYY-MM-DD 格式')
    if args.bandwidth_comparison and args.strategy is not None:
        parser.error('带宽对照模式使用 --methods 选择算法，--strategy 仅用于原有 K 扫描')
    if args.round_budget_bytes is not None:
        if not args.bandwidth_comparison:
            parser.error('--round-budget-bytes 需要与 --bandwidth-comparison 或 --methods 同用')
        if args.round_budget_bytes <= 0:
            parser.error('--round-budget-bytes 必须为正')

    os.chdir(Path(__file__).resolve().parent)
    seeds = list(dict.fromkeys(args.seeds if args.seeds is not None else [args.seed]))
    if args.bandwidth_comparison:
        args.methods = list(dict.fromkeys(args.methods or BANDWIDTH_METHODS))
        args.neighbors = args.neighbors or ([3] if args.round_budget_bytes is not None else [1])
        summary_bytes, model_exchange_bytes = measure_payload_sizes(args.train_days, args.train_date)
        if args.round_budget_bytes is not None and args.round_budget_bytes < summary_bytes:
            parser.error(f'单轮预算至少需要 {summary_bytes} 字节才能交换所有候选摘要')
        budgets = {k: args.round_budget_bytes if args.round_budget_bytes is not None
                   else summary_bytes + k * model_exchange_bytes for k in args.neighbors}
        methods = [(method, BANDWIDTH_METHODS[method]) for method in args.methods]
    else:
        args.neighbors = args.neighbors or [0, 1, 2, 3]
        args.strategy = args.strategy or ['nearest']
        budgets = dict.fromkeys(args.neighbors)
        methods = [(None, strategy) for strategy in dict.fromkeys(args.strategy)]
    jobs = [(method, strategy, k, seed, budget) for seed in seeds
            for method, strategy in methods for k, budget in budgets.items()]
    directory = args.output_root / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    directory.mkdir(parents=True)
    config = {**vars(args), 'output_root': str(args.output_root), 'resolved_round_budgets_bytes': budgets}
    (directory / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    results = []
    workers = min(args.workers, len(jobs), os.cpu_count() or 1)
    print(f'并行进程: {workers}；数据: {args.train_days} 天；结果: {directory}', flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn')) as pool:
        futures = [pool.submit(run_experiment, strategy, k, seed, args.epochs, args.train_days,
                               str(directory), args.train_date, method=method, round_budget_bytes=budget)
                   for method, strategy, k, seed, budget in jobs]
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            (directory / 'summary.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
            with (directory / 'plot_data.csv').open('w', newline='', encoding='utf-8') as stream:
                fieldnames = ['method', 'strategy', 'neighbors', 'seed', 'epochs', 'train_days',
                              'round_budget_bytes', 'effective_neighbors',
                              'rounds', 'descriptor_bytes', 'request_bytes', 'actor_bytes',
                              'total_bytes', 'mean_round_total_bytes', 'max_receiver_round_bytes',
                              'max_asa_descriptor_bytes', 'max_full_asa_bytes',
                              'evaluation_start_hour', 'evaluation_date',
                              'evaluation_hours',
                              'system_cost_cny', 'system_carbon_cost_cny',
                              *[f'agent_{index}_final_100_episode_reward' for index in range(4)],
                              *[f'agent_{index}_cost_cny' for index in range(4)],
                              *[f'agent_{index}_carbon_cost_cny' for index in range(4)]]
                writer = csv.DictWriter(stream, fieldnames=fieldnames)
                writer.writeheader()
                for item in sorted(results, key=lambda row: (row['method'], row['neighbors'], row['seed'])):
                    row = {key: item.get(key) for key in fieldnames}
                    for index in range(4):
                        row[f'agent_{index}_final_100_episode_reward'] = (
                            item['final_100_episode_reward_per_park'][index]
                        )
                        row[f'agent_{index}_cost_cny'] = item['park_costs_cny'][f'agent_{index}']
                        row[f'agent_{index}_carbon_cost_cny'] = item['park_carbon_costs_cny'][f'agent_{index}']
                    writer.writerow(row)
            print(f"完成 {result['method']} seed={result['seed']}，"
                  f"实际 K 上限={result['effective_neighbors']}，通信轮数={result['rounds']}", flush=True)


if __name__ == '__main__':
    main()
