"""按环境步模拟错峰通信，仅历史策略缓存各园区最近两次上传的主干。"""

import math
import random
from dataclasses import dataclass

import torch

from flcore.algorithm.IDDPG import IDDPG
from chinese_run.aggregation import (
    Policy, compensate_backbone, direction_cosine, evolution_rate, mix_backbones, normalize_weights,
    trial_backbone,
)


@dataclass(frozen=True)
class Snapshot:
    step: int
    version: int
    backbone: dict[str, torch.Tensor]
    rate: float | None = None
    ema_rate: float | None = None
    cosine: float | None = None


class ModelCenter:
    def __init__(self, policy: Policy, smoothing: float) -> None:
        self.policy = policy
        self.smoothing = smoothing
        self.previous: dict[int, Snapshot] = {}
        self.latest: dict[int, Snapshot] = {}

    def upload(self, index: int, actor: torch.nn.Module, step: int) -> Snapshot:
        """保存聚合前的独立快照并返回它，按需保留上一版并在上传时更新一次速率。"""
        previous = self.latest.get(index)
        version = previous.version + 1 if previous else 1
        shared = {id(p) for p in actor.shared_parameters()}
        backbone = {
            name: p.detach().clone() for name, p in actor.named_parameters() if id(p) in shared
        }
        rate = ema_rate = cosine = None
        use_rate = self.policy.weighting in ("rate", "relative_rate")
        if previous and (use_rate or self.policy.compensate):
            interval = step - previous.step
            if interval <= 0:
                raise ValueError(f"园区 {index} 上传时间未递增，step={step}")
            if self.policy.adaptive and index in self.previous:
                # 新版到达时三版同时可用，计算后仅保留余弦和最近两版。
                cosine = direction_cosine(self.previous[index].backbone, previous.backbone, backbone)
            if use_rate:
                rate = evolution_rate(previous.backbone, backbone, interval)
                # 首个有效间隔直接初始化，避免用零速率低估早期变化。
                ema_rate = rate if previous.ema_rate is None else (
                    self.smoothing * previous.ema_rate + (1 - self.smoothing) * rate
                )
            self.previous[index] = previous
        snapshot = Snapshot(step, version, backbone, rate, ema_rate, cosine)
        self.latest[index] = snapshot
        return snapshot


@torch.no_grad()
def visit(model: IDDPG, center: ModelCenter, index: int, step: int,
          rng: random.Random, half_life: float, self_score: float,
          alpha: float, gamma: float) -> dict:
    """上传并更新接收方共享主干，返回通信记录。

    alpha 控制相对漂移衰减，gamma 控制历史轨迹外推。只有一版时按年龄加权且不外推。
    rng 和 self_score 仅供旧 A/B 实验使用。
    """
    policy = center.policy
    actor = model.actors[index]
    local = center.upload(index, actor, step)
    peers = {j: snap for j, snap in center.latest.items() if j != index}
    record = dict(step=step, receiver=index, version=local.version, self_weight=1.0, peers=[],
                  decision="empty", proposed_external=0.0,
                  competition=policy.weighting, compensate=policy.compensate)
    if not peers:
        return record

    legacy = policy.weighting == "legacy"
    if legacy:
        observations = model.replay.sample(model.batch_size, rng=rng)[0]
        states = torch.as_tensor(observations[:, model._obs_slices[index]],
                                 device=next(actor.parameters()).device)
        critic = model.critics[index]
        baseline = critic(states, actor(states))
    mean_rate = None
    if policy.weighting == "relative_rate":
        # 包含本次上传的接收方。未形成首个有效间隔的园区不按零速率计入。
        rates = [s.ema_rate for s in center.latest.values() if s.ema_rate is not None]
        mean_rate = math.fsum(rates) / len(rates) if rates else None
        record["mean_rate"] = mean_rate
    sources = {}
    for j, snap in peers.items():
        age = step - snap.step
        previous = center.previous.get(j)
        freshness = 2.0 ** (-age / half_life)
        peer = dict(source=j, version=snap.version, upload_step=snap.step,
                    age=age, freshness=freshness, score=freshness)
        record["peers"].append(peer)
        sources[j] = snap.backbone
        if previous:
            interval = snap.step - previous.step
            peer.update(previous_version=previous.version, interval=interval)
        if policy.weighting == "equal":
            peer["score"] = 1.0
        elif policy.weighting == "rate":
            drift = age * snap.ema_rate if snap.ema_rate is not None else None
            peer.update(rate=snap.rate, ema_rate=snap.ema_rate, drift=drift)
            if drift is not None:
                peer["score"] = math.exp(-alpha * drift)
        elif policy.weighting == "relative_rate":
            ratio = 1.0
            if snap.ema_rate is not None and mean_rate is not None:
                ratio = (snap.ema_rate + 1e-8) / (mean_rate + 1e-8)
            peer.update(rate=snap.rate, ema_rate=snap.ema_rate, relative_rate=ratio,
                        score=2.0 ** (-age / half_life * ratio))
        if policy.compensate:
            coefficient = gamma
            if policy.adaptive:
                coefficient = max(0.0, snap.cosine or 0.0)
                peer["cosine"] = snap.cosine
            peer["gamma"] = coefficient
            # 最多外推一次历史增量，避免长时间缺席导致无界放大。
            factor = min(1.0, coefficient * age / interval) if previous else 0.0
            peer["factor"] = factor
            if previous:
                sources[j] = compensate_backbone(previous.backbone, snap.backbone, factor)
        if not legacy:
            continue
        # 临时替换共享层，保留接收方的动作输出层，不改动正在训练的参数。
        trial = trial_backbone(local.backbone, snap.backbone, policy.trial_ratio)
        actions = torch.func.functional_call(actor, trial, (states,))
        delta = critic(states, actions) - baseline
        gain = delta.mean().item()
        if not math.isfinite(gain):
            raise FloatingPointError(f"贡献异常 step={step}, receiver={index}, source={j}")
        peer["gain"] = gain
        peer["score"] = max(gain, 0.0) * freshness

    entries = record["peers"]
    weight = normalize_weights(entries, self_score if legacy else 1.0)
    record["proposed_external"] = 1 - weight
    if weight == 1:
        record["decision"] = "filtered"
        return record
    candidate = mix_backbones(local.backbone, sources, entries, weight)
    record.update(self_weight=weight, decision="accepted")
    for name, param in actor.named_parameters():
        if name in candidate:
            param.copy_(candidate[name])
    return record
