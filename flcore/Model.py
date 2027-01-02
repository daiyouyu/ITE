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

class CentralizedGRUActor(nn.Module):
    """C-DDPG 基线，按时间步编码所有园区的联合观测，直接输出联合动作。"""

    def __init__(self, state_dim: int, action_dim: int, max_action: float = 1.0):
        super().__init__()
        self.max_action = max_action
        self.gru = nn.GRU(state_dim, 256, batch_first=True)
        self.policy = nn.Sequential(
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, action_dim), nn.Tanh(),
        )

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        """输入 [B,T,S]，返回 [B,A]。单帧 [S] 或 [B,S] 按长度 1 处理。"""
        if states.ndim not in (1, 2, 3) or states.shape[-1] != self.gru.input_size:
            raise ValueError(f"联合观测应具有 {self.gru.input_size} 个特征，实际为 {states.shape}")
        if states.ndim < 3:
            states = states.reshape(-1, 1, self.gru.input_size)
        if not states.size(1):
            raise ValueError("联合观测序列不能为空")
        _, hidden = self.gru(states)
        return self.policy(hidden[-1]) * self.max_action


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
    使用门控融合 GRU 和共享主干特征，再由园区专属动作头生成动作。

    各园区独立 GRU 将不同维度的观测映射到统一的特征空间。启用全局上下文时，
    通过 joint_actions 对齐各园区同一时刻的观测并聚合共享特征。

    Args:
        obs_dims: 按固定园区顺序排列的观测维度。
        action_dims: 与 ``obs_dims`` 顺序一致的动作维度。
        max_action: Actor 输出动作的绝对值上限。
        local_hidden_dim: 主干第一层宽度。
        global_hidden_dim: 主干输出和动作头隐藏层宽度。
        hidden_dim: 各园区 GRU 的隐藏状态维度。
        use_gating: 关闭时仅将共享特征送入动作头。
        use_layer_norm: 分别归一化本地和共享特征，加载旧模型时关闭。
        global_context: 使用所有园区共享特征的均值，旧模型默认关闭。
        shared_policy: 所有园区共用一套输入归一化和门控，仅 GRU 和动作头独立。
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
        global_context: bool = False,
        shared_policy: bool = False,
    ) -> None:
        super().__init__()
        self.obs_dims = tuple(int(dim) for dim in obs_dims)
        self.action_dims = tuple(int(dim) for dim in action_dims)
        if not self.obs_dims or len(self.obs_dims) != len(self.action_dims):
            raise ValueError("obs_dims 和 action_dims 必须非空且长度一致")
        if any(dim <= 0 for dim in self.obs_dims + self.action_dims):
            raise ValueError("观测维度和动作维度必须均大于 0")
        self.shared_policy = shared_policy
        branches = 1 if shared_policy else len(self.obs_dims)
        self.last_gates: list[torch.Tensor | None] = [None] * len(self.obs_dims)
        self.max_action = float(max_action)
        self.global_context = global_context
        self.head = nn.ModuleList(
            nn.GRU(obs_dim, hidden_dim, batch_first=True)
            for obs_dim in self.obs_dims
        )
        self.local_norms = nn.ModuleList(
            nn.LayerNorm(hidden_dim) if use_layer_norm else nn.Identity()
            for _ in range(branches)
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
                GatedResidualFusion(hidden_dim, global_hidden_dim) for _ in range(branches)
            )

    def local_parameters(self, agent_index: int) -> list[nn.Parameter]:
        """返回指定园区由本地 Critic 优化的参数，不包含共享主干。"""
        if self.shared_policy:
            return [*self.head[agent_index].parameters(), *self.action_heads[agent_index].parameters()]
        modules = [self.head[agent_index], self.local_norms[agent_index], self.action_heads[agent_index]]
        if self.fusions:
            modules.append(self.fusions[agent_index])
        return [parameter for module in modules for parameter in module.parameters()]

    def _encode_gru(self, obs: torch.Tensor, agent_index: int) -> torch.Tensor:
        """
        根据本地观测和园区索引返回独立 GRU 的末步隐藏状态。

        obs 支持单条 [D]、单步批次 [B, D] 和序列批次 [B, T, D]。
        每条序列只使用最后一步的隐藏状态，单条输入保留批次维。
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
        return hidden[-1]

    def _encode(self, obs: torch.Tensor, agent_index: int) -> tuple[torch.Tensor, torch.Tensor]:
        """单园区推理时分别返回归一化的本地和主干特征。"""
        hidden = self._encode_gru(obs, agent_index)
        local = self.local_norms[0 if self.shared_policy else agent_index](hidden)
        return local, self.shared_norm(self.backbone(local))

    def _decode(self, local: torch.Tensor, features: torch.Tensor, agent_index: int) -> torch.Tensor:
        """按园区计算门值，共用参数时也分别记录各园区的在线门值。"""
        if self.fusions:
            fusion = self.fusions[0 if self.shared_policy else agent_index]
            features = fusion(local, features)
            if not torch.is_grad_enabled() and local.size(0) == 1:
                self.last_gates[agent_index] = fusion.last_gate
        return self.action_heads[agent_index](features) * self.max_action

    def forward(self, obs: torch.Tensor, agent_index: int) -> torch.Tensor:
        """用单园区观测生成动作，多园区全局上下文模式须改用 joint_actions。"""
        if self.global_context and len(self.obs_dims) > 1:
            raise ValueError("全局上下文需要所有园区同一时刻的观测，请调用 joint_actions 或 DDPGAgent.select_action")
        actions = self._decode(*self._encode(obs, agent_index), agent_index)
        return actions.squeeze(0) if obs.ndim == 1 else actions

    def joint_actions(self, states: torch.Tensor, *, isolate_local: bool = False) -> list[torch.Tensor]:
        """按固定园区顺序从联合输入 [S]、[B,S] 或 [B,T,S] 生成各园区动作。

        全局更新时允许所有园区的动作对共享主干求导。本地更新设置 isolate_local，
        仅保留各园区对自身编码的梯度，不改变前向使用的均值。
        """
        observations = torch.split(states, self.obs_dims, dim=-1)
        hidden = [self._encode_gru(obs, i) for i, obs in enumerate(observations)]
        # 统一为 [批次, 园区, 特征]，Linear 和 LayerNorm 仅作用于最后一维。
        if self.shared_policy:
            local = self.local_norms[0](torch.stack(hidden, dim=1))
        else:
            local = torch.stack([norm(h) for norm, h in zip(self.local_norms, hidden)], dim=1)
        shared = self.shared_norm(self.backbone(local))
        features = shared
        if self.global_context:
            context = shared.mean(dim=1, keepdim=True)
            features = context.expand_as(shared)
            if isolate_local:
                # 其他园区视为常量，当前园区对均值的导数仍为 1/N。
                features = context.detach() + (shared - shared.detach()) / len(hidden)

        if self.shared_policy:
            if self.fusions:
                fusion = self.fusions[0]
                features = fusion(local, features)
                if not torch.is_grad_enabled() and local.size(0) == 1:
                    self.last_gates[:] = fusion.last_gate.unbind(dim=0)
            actions = [head(x) * self.max_action
                       for head, x in zip(self.action_heads, features.unbind(dim=1))]
        else:
            actions = [self._decode(h, z, i) for i, (h, z) in enumerate(
                zip(local.unbind(dim=1), features.unbind(dim=1))
            )]
        return [action.squeeze(0) for action in actions] if states.ndim == 1 else actions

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
