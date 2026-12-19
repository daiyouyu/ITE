"""单园区逐特征门控融合策略，沿用 GRU-DDPG 的回放与本地 Critic。"""
import torch
from torch import nn

from single_run.gru_ddpg import RecurrentDDPG


class GatedFusionGRUActor(nn.Module):
    """结合包含当前帧的历史窗口和当前观测，动态分配每个特征的两路权重。"""

    def __init__(self, obs_dim: int, action_dim: int):
        super().__init__()
        self.head = nn.GRU(obs_dim, 128, batch_first=True)
        self.layer_norm = nn.LayerNorm(128)
        # 保留拼接基线的 64 维当前状态编码，再投影到与历史分支一致的尺度和维度。
        self.current_encoder = nn.Sequential(
            nn.Linear(obs_dim, 64), nn.ReLU(), nn.Linear(64, 128), nn.LayerNorm(128)
        )
        self.gate = nn.Sequential(nn.Linear(256, 128), nn.Sigmoid())
        self.base = nn.Sequential(
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, action_dim), nn.Tanh(),
        )
        self.last_gate: torch.Tensor | None = None

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """将非空窗口 [B,T,D] 映射为 [B,A] 动作，单样本推理时记录历史分支门值。"""
        _, hidden = self.head(obs)
        history = self.layer_norm(hidden[-1])
        current = self.current_encoder(obs[:, -1])
        gate = self.gate(torch.cat((history, current), dim=-1))
        if not torch.is_grad_enabled() and obs.size(0) == 1:
            self.last_gate = gate[0].detach()
        fused = gate * history + (1.0 - gate) * current
        return self.base(fused)


class GatedFusionGRUDDPG(RecurrentDDPG):
    actor_cls = GatedFusionGRUActor
