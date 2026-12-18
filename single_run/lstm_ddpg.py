"""单园区 LSTM-DDPG，只有策略网络使用时序信息。"""
import torch
from torch import nn

from single_run.gru_ddpg import RecurrentDDPG


class LSTMActor(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int):
        super().__init__()
        self.head = nn.LSTM(obs_dim, 128, batch_first=True)
        self.layer_norm = nn.LayerNorm(128)
        self.base = nn.Sequential(nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 128),
                                  nn.ReLU(), nn.Linear(128, action_dim))
        self.foot = nn.Tanh()

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """输入按时间排列的观测窗口，用最后一层末步隐状态生成当前动作。"""
        _, (hidden, _) = self.head(obs)
        return self.foot(self.base(self.layer_norm(hidden[-1])))


class LSTMDDPG(RecurrentDDPG):
    actor_cls = LSTMActor
