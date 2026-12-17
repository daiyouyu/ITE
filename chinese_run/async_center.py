"""按环境步模拟错峰通信，中心仅缓存各园区最近一次上传的主干。"""

import math
import random
from dataclasses import dataclass

import torch

from flcore.algorithm.IDDPG import IDDPG
from chinese_run.aggregation import (
    Policy, baseline_weights, constrained_mix, competition_weights, mix_backbones,
    positive_weights, relative_weights,
    review_gain, trial_backbone,
)


@dataclass(frozen=True)
class Snapshot:
    step: int
    version: int
    backbone: dict[str, torch.Tensor]


class ModelCenter:
    def __init__(self) -> None:
        self.latest: dict[int, Snapshot] = {}

    def upload(self, index: int, actor: torch.nn.Module, step: int) -> Snapshot:
        """保存聚合前的独立快照并返回它，版本只用于追踪，旧版由新版替代。"""
        previous = self.latest.get(index)
        version = previous.version + 1 if previous else 1
        shared = {id(p) for p in actor.shared_parameters()}
        backbone = {
            name: p.detach().clone() for name, p in actor.named_parameters() if id(p) in shared
        }
        snapshot = Snapshot(step, version, backbone)
        self.latest[index] = snapshot
        return snapshot


@torch.no_grad()
def visit(model: IDDPG, center: ModelCenter, index: int, step: int,
          rng: random.Random, half_life: float, self_score: float,
          policy: Policy = Policy(), review_rng: random.Random | None = None) -> dict:
    """上传快照并按组别聚合，返回本次通信记录。动作偏移组跳过 Critic 评价。

    step 和 half_life 均以累计环境步计。self_score 为本地正基准分。
    调用方保证已开始梯度更新，无候选时保留本地模型。
    """
    actor = model.actors[index]
    local = center.upload(index, actor, step)
    peers = {j: snap for j, snap in center.latest.items() if j != index}
    record = dict(step=step, receiver=index, version=local.version, self_weight=1.0, peers=[],
                  decision="empty", review_gain=None, proposed_external=0.0,
                  competition=policy.competition)
    constrained = policy.competition == "action_shift"
    if constrained:
        record.update(beta=0.0, action_shift=0.0, checks=0)
    if not peers:
        return record

    simple = policy.competition in ("equal", "age_only")
    if (simple or constrained) and policy.review:
        raise ValueError("异步基线与动作偏移组不启用 Critic 复评")
    # 两个基线仅依赖快照元信息，通信时不额外采样或执行网络推理。
    if not simple:
        observations = model.replay.sample(model.batch_size, rng=rng)[0]
        states = torch.as_tensor(observations[:, model._obs_slices[index]],
                                 device=next(actor.parameters()).device)
    if not (simple or constrained):
        critic = model.critics[index]
        baseline = critic(states, actor(states))
    for j, snap in peers.items():
        age = step - snap.step
        peer = dict(source=j, version=snap.version, upload_step=snap.step,
                    age=age, freshness=2.0 ** (-age / half_life))
        record["peers"].append(peer)
        if simple or constrained:
            continue
        # 临时替换共享层，保留接收方的动作输出层，不改动正在训练的参数。
        trial = trial_backbone(local.backbone, snap.backbone, policy.trial_ratio)
        actions = torch.func.functional_call(actor, trial, (states,))
        delta = critic(states, actions) - baseline
        gain = delta.mean().item()
        if not math.isfinite(gain):
            raise FloatingPointError(f"贡献异常 step={step}, receiver={index}, source={j}")
        peer["gain"] = gain
        if policy.competition == "stability":
            peer["gain_std"] = delta.std(correction=1 if delta.numel() > 1 else 0).item()

    entries = record["peers"]
    sources = {j: s.backbone for j, s in peers.items()}
    if simple:
        weight = baseline_weights(entries, use_age=policy.competition == "age_only")
    elif constrained:
        candidate, beta, shift, checks = constrained_mix(
            actor, states, local.backbone, sources, entries, policy,
        )
        record.update(beta=beta, action_shift=shift, checks=checks)
        weight = 1.0 - beta
    elif policy.competition:
        weight = competition_weights(entries, policy)
    elif policy.relative:
        weight = relative_weights(entries, policy)
    else:
        weight = positive_weights(entries, self_score)
    record["proposed_external"] = 1 - weight
    if weight == 1:
        record["decision"] = "filtered"
        return record
    if not constrained:
        candidate = mix_backbones(local.backbone, sources, entries, weight)
    if policy.review:
        if review_rng is None:
            raise ValueError("复评需要独立随机源")
        batch = model.replay.sample(model.batch_size, rng=review_rng)[0]
        check = torch.as_tensor(batch[:, model._obs_slices[index]], device=states.device)
        record["review_gain"] = review_gain(actor, critic, check, candidate)
        if record["review_gain"] <= policy.min_gain:
            record["decision"] = "rejected"
            for peer in entries:
                peer["proposed_weight"] = peer["weight"]
                peer["weight"] = 0.0
            return record
    record.update(self_weight=weight, decision="accepted")
    for name, param in actor.named_parameters():
        if name in candidate:
            param.copy_(candidate[name])
    return record
