"""与 IDDPG 一致的单园区 MLP 策略和本地 Critic。"""
import torch

from flcore.Model import Actor
from single_run.gru_ddpg import RecurrentDDPG


class MLPActor(Actor):
    def __init__(self, obs_dim: int, action_dim: int):
        super().__init__(obs_dim, action_dim, max_action=1.0)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """共用序列回放接口时只取当前帧，也支持直接输入单步观测。"""
        return super().forward(obs[:, -1] if obs.ndim == 3 else obs)


class SingleDDPG(RecurrentDDPG):
    """使用长度为 1 的窗口，共享三种策略的单步 TD 更新。"""

    actor_cls = MLPActor
