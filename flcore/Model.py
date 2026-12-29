import torch.nn as nn
import torch
from collections.abc import Sequence

# ----------------------------
# Networks
# ----------------------------


class Actor(nn.Module):
    def __init__(self, obs_dim, action_dim, max_action):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(obs_dim, 64),
            nn.ReLU(),
        )
        self.base = nn.Sequential(
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim),
        )
        self.foot = nn.Sequential(
            nn.Tanh()
        )

    def shared_parameters(self) -> tuple[nn.Parameter, ...]:
        """返回观测编码层和隐藏层参数，最后的动作映射层由园区本地训练。"""
        return (*self.head.parameters(), *self.base[:-1].parameters())

    def forward(self, obs):
        out = self.head(obs)
        out = self.base(out)
        out = self.foot(out)
        return out

class GRU_Actor(nn.Module):
    def __init__(self, 
                 obs_dim, 
                 action_dim,
                 hidden_dim:int=128,
        ):
        super().__init__()
        self.head = nn.GRU(obs_dim, hidden_dim, batch_first=True)
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.base = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim),
        )
        self.foot = nn.Sequential(
            nn.Tanh()
        )

    def forward(self, obs):
        out, hn = self.head(obs)
        # 我们只关心最后一个时间步的输出
        out = hn[-1]
        out = self.layer_norm(out)
        out = self.base(out)
        out = self.foot(out)
        return out


class GatedResidualFusion(nn.Module):
    """园区独立的逐特征门控，保留本地特征并调节共享主干的增量。"""

    def __init__(self, hidden_dim: int, global_hidden_dim: int) -> None:
        super().__init__()
        # 默认两路均为 128 维，只有自定义宽度不同时才投影本地残差。
        self.projection = (
            nn.Identity() if hidden_dim == global_hidden_dim
            else nn.Linear(hidden_dim, global_hidden_dim)
        )
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim + global_hidden_dim, global_hidden_dim),
            nn.Sigmoid(),
        )
        self.last_gate: torch.Tensor | None = None

    def forward(self, local: torch.Tensor, shared: torch.Tensor) -> torch.Tensor:
        """融合同批次的本地和共享特征，返回与共享特征等宽的向量。"""
        gate = self.gate(torch.cat((local, shared), dim=-1))
        # 只记录在线选动作时的门值，避免把训练回放批次混入策略统计。
        if not torch.is_grad_enabled() and gate.size(0) == 1:
            self.last_gate = gate[0].detach()
        return self.projection(local) + gate * shared


class StructuredCentralizedActor(nn.Module):
    """
    使用园区独立门控融合 GRU 和共享主干特征，再由园区专属动作头生成动作。

    各园区观测必须具有相同维度及字段语义；主干只有一份参数，
    每次调用仅处理指定园区的观测，不融合其他园区的信息。

    Args:
        obs_dims: 按固定园区顺序排列的观测维度。
        action_dims: 与 ``obs_dims`` 顺序一致的动作维度。
        max_action: Actor 输出动作的绝对值上限。
        local_hidden_dim: 主干第一层宽度。
        global_hidden_dim: 主干输出和动作头隐藏层宽度。
        hidden_dim: 各园区 GRU 的隐藏状态维度。
        use_gating: 关闭时仅将共享特征送入动作头。
        use_layer_norm: 分别归一化本地和共享特征，加载旧模型时关闭。
    """

    def __init__(
        self,
        obs_dims: Sequence[int],
        action_dims: Sequence[int],
        max_action: float = 1.0,
        local_hidden_dim: int = 256,
        global_hidden_dim: int = 128,
        hidden_dim: int = 128,
        use_gating: bool = True,
        use_layer_norm: bool = True,
    ) -> None:
        super().__init__()
        self.obs_dims = tuple(int(dim) for dim in obs_dims)
        self.action_dims = tuple(int(dim) for dim in action_dims)
        if not self.obs_dims or len(self.obs_dims) != len(self.action_dims):
            raise ValueError("obs_dims 和 action_dims 必须非空且长度一致")
        if any(dim <= 0 for dim in self.obs_dims + self.action_dims):
            raise ValueError("观测维度和动作维度必须均大于 0")
        if len(set(self.obs_dims)) != 1:
            raise ValueError("共享主干要求各园区观测维度一致，且字段语义对齐")

        self.max_action = float(max_action)
        self.head = nn.ModuleList(
            nn.GRU(obs_dim, hidden_dim, batch_first=True)
            for obs_dim in self.obs_dims
        )
        self.local_norms = nn.ModuleList(
            nn.LayerNorm(hidden_dim) if use_layer_norm else nn.Identity()
            for _ in self.obs_dims
        )
        # 共享分支固定尺度，避免可学习的缩放再次放大门控输入。
        self.shared_norm = (
            nn.LayerNorm(global_hidden_dim, elementwise_affine=False)
            if use_layer_norm else nn.Identity()
        )
        self.backbone = nn.Sequential(
            nn.Linear(hidden_dim, local_hidden_dim),
            nn.ReLU(),
            nn.Linear(local_hidden_dim, global_hidden_dim),
            nn.ReLU(),
            nn.Linear(global_hidden_dim, global_hidden_dim),
            nn.ReLU(),
        )
        self.action_heads = nn.ModuleList(
            nn.Sequential(
                nn.Linear(global_hidden_dim, action_dim),
                nn.Tanh(),
            )
            for action_dim in self.action_dims
        )
        self.fusions = nn.ModuleList()
        if use_gating:
            self.fusions.extend(
                GatedResidualFusion(hidden_dim, global_hidden_dim) for _ in self.obs_dims
            )

    def local_parameters(self, agent_index: int) -> list[nn.Parameter]:
        """返回指定园区由本地 Critic 优化的参数，不包含共享主干。"""
        modules = [self.head[agent_index], self.local_norms[agent_index], self.action_heads[agent_index]]
        if self.fusions:
            modules.append(self.fusions[agent_index])
        return [parameter for module in modules for parameter in module.parameters()]

    def forward(self, obs: torch.Tensor, agent_index: int) -> torch.Tensor:
        """
        根据本地观测和园区索引生成该园区动作。

        obs 支持单条 [D]、单步批次 [B, D] 和序列批次 [B, T, D]。
        每条序列只输出最后一步的动作，单条输入返回一维动作。
        园区索引越界或观测维度不匹配时抛出 ValueError。
        """
        if not 0 <= agent_index < len(self.obs_dims):
            raise ValueError(f"园区索引越界: agent_index={agent_index}")
        if obs.ndim not in (1, 2, 3) or (obs.ndim == 3 and obs.size(1) == 0):
            raise ValueError(f"观测应为 [D]、[B, D] 或 [B, T, D]，且 T > 0，实际为 {obs.shape}")
        if obs.shape[-1] != self.obs_dims[agent_index]:
            raise ValueError(
                f"本地观测维度不匹配: expected={self.obs_dims[agent_index]}, "
                f"actual={obs.shape[-1]}"
            )

        # 回放池中的批次样本相互独立，不能让 GRU 沿批次维传递隐藏状态。
        sequence = obs if obs.ndim == 3 else obs.reshape(-1, 1, obs.size(-1))
        _, hidden = self.head[agent_index](sequence)
        local = self.local_norms[agent_index](hidden[-1])
        features = self.shared_norm(self.backbone(local))
        if self.fusions:
            features = self.fusions[agent_index](local, features)
        actions = self.action_heads[agent_index](features) * self.max_action
        return actions.squeeze(0) if obs.ndim == 1 else actions

class Critic(nn.Module):
    """Centralized critic: input = concat(all_obs, all_actions)"""
    def __init__(self, total_obs_dim, total_action_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(total_obs_dim + total_action_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 1)
        )

    def tail_parameters(self) -> tuple[nn.Parameter, ...]:
        """返回输入投影层之后的参数，供不同输入维度的 Critic 共享。"""
        return tuple(self.net[1:].parameters())

    def forward(self, all_obs, all_actions):
        x = torch.cat([all_obs, all_actions], dim=1)
        return self.net(x)

# split an original model into a base and a head
class BaseHeadSplit(nn.Module):
    def __init__(self, head ,base, foot):
        super(BaseHeadSplit, self).__init__()
        self.head = head
        self.base = base
        self.foot = foot

    def forward(self, x):
        out = self.head(x)
        out = self.base(out)
        out = self.foot(out)

        return out
