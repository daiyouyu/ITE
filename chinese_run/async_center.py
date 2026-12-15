"""按环境步模拟错峰通信，中心仅缓存各园区最近一次上传的主干。"""

import math
import random
from dataclasses import dataclass

import torch

from flcore.algorithm.IDDPG import IDDPG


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
          rng: random.Random, half_life: float, self_score: float) -> dict:
    """上传并用本地 Critic 评估其他快照，返回本次通信记录。

    step 和 half_life 均以累计环境步计。self_score 为本地正基准分。
    调用方保证已开始梯度更新，无候选或无正贡献时保留本地模型。
    """
    actor = model.actors[index]
    critic = model.critics[index]
    local = center.upload(index, actor, step)
    peers = {j: snap for j, snap in center.latest.items() if j != index}
    record = dict(step=step, receiver=index, version=local.version, self_weight=1.0, peers=[])
    if not peers:
        return record

    # 联合回放仅用于沿用已有存储接口，所有候选共用接收方的同一批本地观测。
    observations = model.replay.sample(model.batch_size, rng=rng)[0]
    states = torch.as_tensor(observations[:, model._obs_slices[index]],
                             device=next(actor.parameters()).device)
    baseline = critic(states, actor(states))
    for j, snap in peers.items():
        # 临时替换共享层，保留接收方的动作输出层，不改动正在训练的参数。
        actions = torch.func.functional_call(actor, snap.backbone, (states,))
        gain = (critic(states, actions) - baseline).mean().item()
        if not math.isfinite(gain):
            raise FloatingPointError(f"贡献异常 step={step}, receiver={index}, source={j}")
        age = step - snap.step
        freshness = 2.0 ** (-age / half_life)
        score = max(gain, 0.0) * freshness
        record["peers"].append(dict(source=j, version=snap.version, upload_step=snap.step,
                                    age=age, gain=gain, freshness=freshness, score=score))

    total = self_score + sum(p["score"] for p in record["peers"])
    record["self_weight"] = self_score / total
    for peer in record["peers"]:
        peer["weight"] = peer["score"] / total
    if total > self_score:
        for name, param in actor.named_parameters():
            if name not in local.backbone:
                continue
            param.copy_(local.backbone[name] * record["self_weight"])
            for peer in record["peers"]:
                if peer["weight"] > 0:
                    param.add_(peers[peer["source"]].backbone[name], alpha=peer["weight"])
    return record
