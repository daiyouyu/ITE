"""DSFA 两阶段通信仿真：摘要筛选、按需 Actor 传输及有效载荷统计。"""

import random

import numpy as np
import torch


MODEL_VERSION_BYTES = 8
MODEL_REQUEST_BYTES = 16


def select_neighbors(
    distances: np.ndarray, candidates: list[int], strategy: str,
    neighbors: int, rng: np.random.Generator,
) -> list[int]:
    """按距离选邻居；neighbors 不含自身，在线邻居不足时全部选取。

    mixed 保留 K-1 个最近邻，再随机探索一个；K=1 时退化为随机。
    距离相同按园区索引排序，保证结果可复现。
    """
    if strategy not in {'all', 'nearest', 'farthest', 'random', 'mixed'}:
        raise ValueError(f'未知通信选择策略: {strategy}')
    if neighbors < 0:
        raise ValueError('neighbors 不能为负数')
    # K=0 保留第一阶段摘要通信，但第二阶段不请求 Actor；自身仍参与聚合。
    if neighbors == 0:
        count = 0
    elif strategy == 'all':
        count = len(candidates)
    else:
        count = min(neighbors, len(candidates))
    if strategy == 'random':
        return sorted(rng.choice(candidates, size=count, replace=False).tolist())
    if not np.isfinite(distances[candidates]).all():
        raise ValueError('候选动作距离包含非有限数值')
    ordered = sorted(candidates, key=lambda j: (float(distances[j]), j))
    if strategy in {'all', 'nearest'}:
        return ordered[:count]
    if strategy == 'farthest':
        return sorted(candidates, key=lambda j: (-float(distances[j]), j))[:count]
    chosen = ordered[:max(0, count - 1)]
    if count:
        chosen.append(int(rng.choice([j for j in ordered if j not in chosen])))
    return chosen


def aggregate_selected(
    model, online_agents: list[int] | None = None, *, strategy: str = 'nearest',
    neighbors: int = 1, seed: int = 0, aggregate_critic_tail: bool = False,
    uniform: bool = False, selected_descriptors_only: bool = False,
    round_budget_bytes: int | None = None,
) -> np.ndarray | None:
    """执行一次两阶段 DSFA，返回完整权重矩阵，历史不足则返回 None。

    使用本地历史动作均值到候选当前动作的距离。命名动作只比较共同项，
    以 RMSE 作为距离。自身始终参与，缺少共同动作的邻居不进入候选集。
    离线园区不收发。按有向单播累计 float32 摘要、int64 版本号、
    两个 int64 请求字段及模型参数字节，不包含网络协议头和重传。
    aggregate_critic_tail 启用时，Critic 尾部使用与 Actor 相同的邻居和权重。
    uniform 表示等权聚合；随机等权时无需动作摘要，按距离筛选时仍需交换摘要。
    selected_descriptors_only 表示随机选择后只向入选园区索取摘要，用于相似度加权。
    round_budget_bytes 按每个接收方计入摘要、发出的请求及收到的模型，
    各组均按 ASA 的载荷确定 K。
    通信记录保存在 model.communication_records；本函数不建立真实连接。
    """
    online = list(range(model.n_agents)) if online_agents is None else list(online_agents)
    if len(set(online)) != len(online) or any(i < 0 or i >= model.n_agents for i in online):
        raise ValueError('online_agents 包含无效或重复索引')
    # 在修改模型或消耗训练随机数之前校验配置。
    select_neighbors(np.zeros(model.n_agents), [], strategy, neighbors, np.random.default_rng(seed))
    if selected_descriptors_only and strategy != 'random':
        raise ValueError('仅交换入选园区摘要要求随机选择')
    if round_budget_bytes is not None and round_budget_bytes <= 0:
        raise ValueError('单轮通信预算必须为正')
    if not online or model.replay.size() < model.batch_size:
        return None
    uses_descriptors = strategy != 'random' or not uniform
    if uses_descriptors and any(not model.proto_history[i] for i in online):
        return None

    actor_parameters = {i: model.actor_aggregation_parameters(i) for i in online}
    actor_sizes = {i: sum(p.numel() * p.element_size() for p in actor_parameters[i]) for i in online}
    critic_parameters = {i: model.critics[i].tail_parameters() for i in online} if aggregate_critic_tail else {}
    critic_sizes = {i: sum(p.numel() * p.element_size() for p in critic_parameters.get(i, ())) for i in online}
    # 摘要沿用 Actor 输出的浮点精度，版本号随摘要发送。
    summary_sizes = {i: model.action_dims[i] * actor_parameters[i][0].element_size() + MODEL_VERSION_BYTES
                     for i in online}
    asa_summary_bytes = {i: sum(summary_sizes[j] for j in online if i != j) for i in online}
    peer_costs = {i: MODEL_REQUEST_BYTES + actor_sizes[i] + critic_sizes[i] for i in online}
    full_asa_bytes = {i: asa_summary_bytes[i] + sum(peer_costs[j] for j in online if i != j) for i in online}
    effective_neighbors = len(online) - 1 if strategy == 'all' and neighbors else min(neighbors, len(online) - 1)
    if round_budget_bytes is not None:
        remaining = round_budget_bytes - max(asa_summary_bytes.values())
        if remaining < 0:
            raise ValueError(f'单轮预算 {round_budget_bytes} 字节不足以交换候选摘要'
                             f'（最多需要 {max(asa_summary_bytes.values())} 字节）')
        # 使用共同上限，避免摘要更少的基线因此拉取更多模型。
        effective_neighbors = min(effective_neighbors, remaining // max(peer_costs.values()))

    if not hasattr(model, 'communication_records'):
        model.communication_records = []
        model.communication_rng = np.random.default_rng(seed)
        model.communication_replay_rng = random.Random(seed)
    round_id = len(model.communication_records)
    match_indices = model.match_indices
    with torch.no_grad():
        descriptors = {}
        if uses_descriptors:
            replay_rng = model.communication_replay_rng if match_indices is not None else None
            obs, _, _, _, _ = model.replay.sample(model.batch_size, rng=replay_rng)
            obs = torch.as_tensor(obs, dtype=torch.float32, device=actor_parameters[online[0]][0].device)
            # 历史行为参考始终留在本地，只有当前动作均值参与交换。
            descriptors = {j: model.actors[j](obs[:, model._obs_slices[j]]).mean(0).cpu() for j in online}
            references = {i: torch.stack(model.proto_history[i]).mean(0).cpu() for i in online}
        distances = np.full((model.n_agents, model.n_agents), np.nan)
        weights = np.zeros_like(distances)
        selected = np.zeros_like(distances, dtype=bool)
        descriptor_bytes_by_receiver = dict.fromkeys(online, 0)
        preselect = not uses_descriptors or selected_descriptors_only
        # all 的排序规则与 nearest 相同，预算生效后使用统一的数量上限。
        selection_strategy = 'nearest' if strategy == 'all' else strategy
        for i in online:
            common_actions = {} if match_indices is None else {
                j: sorted(match_indices[i].keys() & match_indices[j].keys()) for j in online
            }
            candidates = [j for j in online if j != i and (match_indices is None or common_actions[j])]
            if preselect:
                peers = select_neighbors(distances[i], candidates, selection_strategy,
                                         effective_neighbors, model.communication_rng)
            if uses_descriptors:
                compared_peers = peers if selected_descriptors_only else candidates
                for j in [i, *compared_peers]:
                    if match_indices is None:
                        distance = torch.linalg.vector_norm(references[i] - descriptors[j])
                    else:
                        common = common_actions[j]
                        local = references[i][[match_indices[i][name] for name in common]]
                        peer = descriptors[j][[match_indices[j][name] for name in common]]
                        distance = (local - peer).square().mean().sqrt()
                    distances[i, j] = distance.item()
                descriptor_bytes_by_receiver[i] = (
                    sum(summary_sizes[j] for j in compared_peers) if selected_descriptors_only else asa_summary_bytes[i]
                )
            if not preselect:
                peers = select_neighbors(distances[i], candidates, selection_strategy,
                                         effective_neighbors, model.communication_rng)
            if not peers:
                weights[i, i] = 1.0
                continue
            sources = [i, *peers]
            selected[i, peers] = True
            if uniform:
                weights[i, sources] = 1.0 / len(sources)
            else:
                if not np.isfinite(distances[i, sources]).all():
                    raise ValueError('用于加权的动作距离包含非有限数值')
                inverse = 1.0 / (distances[i, sources] + 1e-8)
                weights[i, sources] = inverse / inverse.sum()

        # 第二阶段仅请求选中模型。先生成所有接收方更新，再统一提交，
        # 保证每次传输的都是本轮聚合前参数，避免原地更新污染后续接收方。
        updates = []
        payload_bytes_by_receiver = descriptor_bytes_by_receiver.copy()
        actor_bytes = critic_bytes = 0
        for i in online:
            peers = np.flatnonzero(selected[i]).tolist()
            if not peers:
                continue
            sources = [i, *peers]
            actor_bytes += sum(actor_sizes[j] for j in peers)
            critic_bytes += sum(critic_sizes[j] for j in peers)
            payload_bytes_by_receiver[i] += sum(peer_costs[j] for j in peers)
            parameters = [actor_parameters[j] + critic_parameters.get(j, ()) for j in sources]
            for column in zip(*parameters, strict=True):
                value = sum(weights[i, j] * parameter.detach()
                            for j, parameter in zip(sources, column))
                updates.append((column[0], value))
        for parameter, value in updates:
            parameter.copy_(value)

    descriptor_bytes = sum(descriptor_bytes_by_receiver.values())
    request_bytes = int(selected.sum()) * MODEL_REQUEST_BYTES
    model.communication_records.append({
        'round': round_id, 'strategy': strategy, 'neighbors': neighbors,
        'effective_neighbors': effective_neighbors, 'round_budget_bytes': round_budget_bytes,
        'online': online, 'selected': selected.tolist(), 'weights': weights.tolist(),
        'descriptor_bytes': descriptor_bytes, 'request_bytes': request_bytes,
        'actor_bytes': actor_bytes, 'critic_bytes': critic_bytes,
        'payload_bytes_by_receiver': payload_bytes_by_receiver,
        'max_asa_descriptor_bytes': max(asa_summary_bytes.values()),
        'max_full_asa_bytes': max(full_asa_bytes.values()),
        'total_bytes': descriptor_bytes + request_bytes + actor_bytes + critic_bytes,
    })
    for i in online:
        model.proto_history[i].clear()
    return weights
