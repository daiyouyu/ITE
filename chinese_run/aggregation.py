"""异步共享主干的演化速率、轨迹补偿和加权聚合。"""

import math
from dataclasses import dataclass
from typing import Literal

import torch

Backbone = dict[str, torch.Tensor]


@dataclass(frozen=True)
class Policy:
    weighting: Literal["equal", "age_only", "rate", "relative_rate", "legacy"] = "age_only"
    compensate: bool = False
    adaptive: bool = False
    trial_ratio: float = 1.0


def direction_cosine(older: Backbone, previous: Backbone, current: Backbone) -> float:
    """按时间顺序读取三版共享主干，返回相邻增量的余弦。零增量不提供方向信息。"""
    first = torch.cat([(previous[k] - older[k]).flatten() for k in current])
    second = torch.cat([(current[k] - previous[k]).flatten() for k in current])
    scale = torch.linalg.vector_norm(first) * torch.linalg.vector_norm(second)
    cosine = (torch.dot(first, second) / (scale + 1e-8)).item()
    if not math.isfinite(cosine):
        raise FloatingPointError("模型更新方向余弦异常")
    return max(-1.0, min(1.0, cosine))


def evolution_rate(previous: Backbone, current: Backbone, interval: int) -> float:
    """返回共享主干整体相对变化量除以上传间隔。间隔必须为正，零范数加小量保护。"""
    if interval <= 0:
        raise ValueError("同一园区上传时间必须递增")
    delta = torch.cat([(current[k] - v).flatten() for k, v in previous.items()])
    base = torch.cat([v.flatten() for v in previous.values()])
    rate = (torch.linalg.vector_norm(delta) / (torch.linalg.vector_norm(base) + 1e-8)).item() / interval
    if not math.isfinite(rate):
        raise FloatingPointError("共享主干演化速率异常")
    return rate


def compensate_backbone(previous: Backbone, current: Backbone, factor: float) -> Backbone:
    """按已限幅的外推系数生成临时主干，系数为零时直接复用只读快照。"""
    if factor == 0:
        return current
    return {k: v + factor * (v - previous[k]) for k, v in current.items()}


def normalize_weights(peers: list[dict], self_score: float = 1.0) -> float:
    """写入外部归一化权重，返回自身权重。无有效外部得分时仅保留本地。"""
    total = self_score + sum(p["score"] for p in peers)
    for peer in peers:
        peer["weight"] = peer["score"] / total
    return self_score / total


def trial_backbone(local: Backbone, source: Backbone, ratio: float) -> Backbone:
    """仅为打分生成临时主干，比例为 1 时直接使用来源快照。"""
    if ratio == 1:
        return source
    return {key: value.lerp(source[key], ratio) for key, value in local.items()}


def mix_backbones(local: Backbone, sources: dict[int, Backbone], peers: list[dict],
                  self_weight: float) -> Backbone:
    """构造待提交主干，保留所有原快照和本地输出层。"""
    result = {key: value * self_weight for key, value in local.items()}
    for peer in peers:
        if peer["weight"] > 0:
            for key, value in result.items():
                value.add_(sources[peer["source"]][key], alpha=peer["weight"])
    return result
