"""可独立替换的试聚合、权重分配和提交前复评。"""

import math
from dataclasses import dataclass
from statistics import fmean, pstdev
from typing import Literal

import torch

Backbone = dict[str, torch.Tensor]


@dataclass(frozen=True)
class Policy:
    trial_ratio: float = 1.0
    relative: bool = False
    review: bool = False
    temperature: float = 1.0
    max_external: float = 0.1
    tolerance: float = 0.05
    min_gain: float = 0.0
    competition: Literal["stability", "action_shift", "equal", "age_only"] | None = None
    shift_limit: float = 0.01
    beta_steps: int = 20


def baseline_weights(peers: list[dict], *, use_age: bool) -> float:
    """给可用快照分配等权或时效权重，返回本地权重。无外部快照时返回 1。"""
    # 自身得分固定为 1，缓存未填满时不为缺席园区预留份额。
    for peer in peers:
        peer["score"] = peer["freshness"] if use_age else 1.0
    total = 1.0 + sum(peer["score"] for peer in peers)
    for peer in peers:
        peer["weight"] = peer["score"] / total
    return 1.0 / total


@torch.no_grad()
def constrained_mix(actor: torch.nn.Module, states: torch.Tensor, local: Backbone,
                    sources: dict[int, Backbone], peers: list[dict],
                    policy: Policy) -> tuple[Backbone, float, float, int]:
    """按时效组合外部主干，返回通过动作约束的主干、β、实际偏移和检查次数。

    states 为固定的本地观测批。偏移按样本平均动作向量的平方距离计算。
    无有效快照或所有正比例均超限时保留原主干。
    """
    total = sum(p["freshness"] for p in peers)
    for peer in peers:
        peer["score"] = peer["freshness"]
        peer["external_share"] = peer["score"] / total if total else 0.0
        peer["weight"] = 0.0
    if not total:
        return local, 0.0, 0.0, 0

    external = {name: torch.zeros_like(value) for name, value in local.items()}
    for peer in peers:
        for name, value in external.items():
            value.add_(sources[peer["source"]][name], alpha=peer["external_share"])
    baseline = actor(states)
    # 非线性网络的动作偏移不一定单调，降序搜索确保取到网格内最大可行比例。
    for k in range(policy.beta_steps, 0, -1):
        beta = k / policy.beta_steps
        candidate = trial_backbone(local, external, beta)
        actions = torch.func.functional_call(actor, candidate, (states,))
        shift = (actions - baseline).square().sum(dim=-1).mean().item()
        if not math.isfinite(shift):
            raise FloatingPointError(f"动作偏移异常，β={beta}")
        if shift <= policy.shift_limit:
            for peer in peers:
                peer["weight"] = beta * peer["external_share"]
            return candidate, beta, shift, policy.beta_steps - k + 1
    return local, 0.0, 0.0, policy.beta_steps


def competition_weights(peers: list[dict], policy: Policy) -> float:
    """本地与外部主干共同归一化，写入各来源分数和权重，返回自身权重。

    本地基准贡献为零，外部贡献按批内 Q 差的样本标准差缩放。无来源时本地权重为 1。
    """
    if policy.competition != "stability":
        raise ValueError(f"未知竞争方式 {policy.competition}")
    values = [0.0, *(p["gain"] / (p["gain_std"] + 1e-8) for p in peers)]

    # 先平移再取指数，防止 C3 在批内波动接近零时溢出。
    peak = max(values)
    local = math.exp((values[0] - peak) / policy.temperature)
    for peer, value in zip(peers, values[1:], strict=True):
        peer["metric"] = value
        peer["score"] = math.exp((value - peak) / policy.temperature) * peer["freshness"]
    total = local + sum(p["score"] for p in peers)
    for peer in peers:
        peer["weight"] = peer["score"] / total if total else 0.0
    return local / total if total else 1.0


def trial_backbone(local: Backbone, source: Backbone, ratio: float) -> Backbone:
    """仅为打分生成临时主干，比例为 1 时直接使用来源快照。"""
    if ratio == 1:
        return source
    return {key: value.lerp(source[key], ratio) for key, value in local.items()}


def positive_weights(peers: list[dict], self_score: float) -> float:
    """按正贡献和缓存时效分配权重，写入候选记录并返回本地权重。"""
    for peer in peers:
        peer["score"] = max(peer["gain"], 0.0) * peer["freshness"]
    total = self_score + sum(p["score"] for p in peers)
    for peer in peers:
        peer["weight"] = peer["score"] / total
    return self_score / total


def relative_weights(peers: list[dict], policy: Policy) -> float:
    """按标准化贡献分配外部份额，绝对收益过低时退出，返回本地权重。"""
    gains = [p["gain"] for p in peers]
    mean, scale = fmean(gains), pstdev(gains) + 1e-8
    # 排除明显有害的来源。其余候选允许小幅负值，防止仅靠排名强制聚合。
    best = max(gains)
    beta = policy.max_external * max(0.0, 1 + min(best, 0.0) / policy.tolerance)
    for peer in peers:
        z = (peer["gain"] - mean) / scale
        peer["z"] = z
        # 减去最大值等价于平移 softmax，单个候选或同分时仅按时效区分。
        exponent = (peer["gain"] - best) / scale / policy.temperature
        peer["score"] = (math.exp(exponent) * peer["freshness"]
                         if peer["gain"] > -policy.tolerance else 0.0)
    total = sum(p["score"] for p in peers)
    for peer in peers:
        peer["weight"] = beta * peer["score"] / total if total else 0.0
    return 1 - beta if total else 1.0


def mix_backbones(local: Backbone, sources: dict[int, Backbone], peers: list[dict],
                  self_weight: float) -> Backbone:
    """构造待提交主干，保留所有原快照，便于复评失败时直接丢弃。"""
    result = {key: value * self_weight for key, value in local.items()}
    for peer in peers:
        if peer["weight"] > 0:
            for key, value in result.items():
                value.add_(sources[peer["source"]][key], alpha=peer["weight"])
    return result


def review_gain(actor: torch.nn.Module, critic: torch.nn.Module,
                states: torch.Tensor, candidate: Backbone) -> float:
    """在新采样的本地状态上计算组合相对原策略的平均 Q 增量。"""
    actions = torch.func.functional_call(actor, candidate, (states,))
    gain = (critic(states, actions) - critic(states, actor(states))).mean().item()
    if not math.isfinite(gain):
        raise FloatingPointError("组合复评出现非有限 Q 差")
    return gain
