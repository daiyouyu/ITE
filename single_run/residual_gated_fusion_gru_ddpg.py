"""以原拼接模型为起点，仅对历史特征进行残差门控。"""
import torch
from torch import nn

from single_run.fusion_gru_ddpg import FusionGRUActor
from single_run.gru_ddpg import RecurrentDDPG


class ResidualGatedFusionGRUActor(FusionGRUActor):
    """门控只调制 128 维历史特征，64 维当前状态直接参与拼接。"""

    alpha: float | torch.Tensor = 0.5

    def __init__(self, obs_dim: int, action_dim: int):
        super().__init__(obs_dim, action_dim)
        # 初始化后会清零，避免额外的随机数消耗改变同种子下 Critic 的初始参数。
        with torch.random.fork_rng(devices=[]):
            self.gate = nn.Linear(128 + 64, 128)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)
        self.last_gate: torch.Tensor | None = None

    def fuse(self, history: torch.Tensor, current: torch.Tensor) -> torch.Tensor:
        """逐通道缩放历史特征后拼接当前状态，初始门值 0.5 时保留原特征。"""
        gate = torch.sigmoid(self.gate(torch.cat((history, current), dim=-1)))
        if not torch.is_grad_enabled() and gate.size(0) == 1:
            self.last_gate = gate[0].detach()
        scale = 1.0 + self.alpha * (2.0 * gate - 1.0)
        return torch.cat((scale * history, current), dim=-1)


class ResidualGatedFusionGRUDDPG(RecurrentDDPG):
    actor_cls = ResidualGatedFusionGRUActor


class AdaptiveResidualGRUActor(ResidualGatedFusionGRUActor):
    """每个历史特征独立学习调制强度，保留统一动作输出层。"""

    def __init__(self, obs_dim: int, action_dim: int):
        super().__init__(obs_dim, action_dim)
        # 与固定 0.5 的模型从相同策略起步，门值偏离 0.5 后 beta 才有非零梯度。
        self.beta = nn.Parameter(torch.zeros(self.gate.out_features))

    @property
    def alpha(self) -> torch.Tensor:
        return self.beta.sigmoid()


class AdaptiveResidualGRUDDPG(ResidualGatedFusionGRUDDPG):
    actor_cls = AdaptiveResidualGRUActor
