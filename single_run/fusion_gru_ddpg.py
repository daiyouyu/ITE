"""融合历史序列和当前观测的单园区 GRU-DDPG。"""
import torch
from torch import nn

from single_run.gru_ddpg import RecurrentDDPG


class FusionGRUActor(nn.Module):
    """以 GRU 提取时序特征，同时让调度策略直接读取当前负荷、电价和储能状态。"""

    def __init__(self, obs_dim: int, action_dim: int):
        super().__init__()
        self.head = nn.GRU(obs_dim, 128, batch_first=True)
        self.layer_norm = nn.LayerNorm(128)
        self.current_encoder = nn.Sequential(nn.Linear(obs_dim, 64), nn.ReLU())
        self.base = nn.Sequential(
            nn.Linear(128 + 64, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, action_dim),
        )
        self.foot = nn.Tanh()

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """接收含当前帧的非空观测窗口 [B,T,D]，返回范围为 [-1,1] 的动作 [B,A]。"""
        _, hidden = self.head(obs)
        history = self.layer_norm(hidden[-1])
        # 两路共用窗口末帧，左侧填充和目标网络的下一窗口均无需额外对齐。
        current = self.current_encoder(obs[:, -1])
        features = self.fuse(history, current)
        return self.foot(self.base(features))

    def fuse(self, history: torch.Tensor, current: torch.Tensor) -> torch.Tensor:
        return torch.cat((history, current), dim=-1)


class FusionGRUDDPG(RecurrentDDPG):
    actor_cls = FusionGRUActor
