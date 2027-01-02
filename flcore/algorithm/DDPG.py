
import json
from dataclasses import asdict
import torch
import torch.nn as nn
import torch.optim as optim
import random
import numpy as np
from collections import deque  # 导入双端队列，用于实现经验回放池
from pathlib import Path

#导入模型
from flcore.Model import CentralizedGRUActor, Critic, StructuredCentralizedActor
from flcore.algorithm.storage_actions import StorageLimits


def _project_gate_gradients(
    local_grads: list[torch.Tensor], global_grads: list[torch.Tensor],
) -> list[torch.Tensor]:
    """按单个园区整组门控参数投影全局梯度，输入为同序的非空梯度列表。

    权重和偏置共用一个投影系数。仅去除与本地梯度冲突的分量，
    本地梯度为零时保留全局梯度，不修改传入的梯度。
    """
    dot = sum((local * shared).sum() for local, shared in zip(local_grads, global_grads))
    norm_sq = sum(local.square().sum() for local in local_grads)
    # 在设备上截取负内积，避免每个园区都同步读取 GPU 标量。
    coefficient = dot.clamp_max(0) / (norm_sq + 1e-12)
    return [shared - coefficient * local for local, shared in zip(local_grads, global_grads)]


def _last_frame(states: torch.Tensor) -> torch.Tensor:
    """为单步 Critic 取序列末帧，兼容原来的二维单步批次。"""
    return states[:, -1] if states.ndim == 3 else states


# 定义经验回放池
class ReplayBuffer:
    def __init__(self, max_size):
        self.buffer = deque(maxlen=max_size)  # 初始化一个双端队列，设置最大容量

    def add(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))  # 将经验存入队列

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)  # 随机采样一个小批量数据
        states, actions, rewards, next_states, dones = zip(*batch)  # 解压采样数据
        return (np.array(states), np.array(actions), np.array(rewards),
                np.array(next_states), np.array(dones))  # 返回 NumPy 数组格式的数据

    def size(self):
        return len(self.buffer)  # 返回经验池中当前存储的样本数量

class DDPGAgent:
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        max_action: float = 1.0,
        gamma: float = 0.99,
        tau: float = 0.005,
        buffer_size: int = 100000,
        batch_size: int = 500,
        lr_actor: float = 1e-4,
        lr_critic: float = 1e-3,
        device: str | None = None,
        obs_dims: list[int] | None = None,
        action_dims: list[int] | None = None,
        use_gating: bool = True,
        use_layer_norm: bool = True,
        gate_global_weight: float = 0.3,
        gate_projection: bool = True,
        global_context: bool = False,
        shared_policy: bool = False,
        storage_limits: list[StorageLimits] | None = None,
        joint_gru: bool = False,
    ):
        """
        初始化共享主干和多动作头，支持纯全局优化及旧版分层优化。

        ``obs_dims`` 和 ``action_dims`` 描述各园区在联合向量中的切分方式。
        未提供时退化为单分支结构，以兼容原有的直接实例化调用。
        use_gating 控制在线和目标策略是否同时使用本地残差门控。
        use_layer_norm 控制两路特征归一化，加载旧权重时设为 False。
        gate_global_weight 为门控梯度中的全局权重，取值 [0, 1]，0 恢复纯本地更新。
        gate_projection 控制是否逐园区消除门控全局梯度中与本地梯度冲突的分量。
        global_context 开启后在线和目标策略均使用跨园区均值，推理须提供联合观测。
        shared_policy 开启时共享归一化和门控，仅用全局 Q 联合优化全部 Actor 参数。
        storage_limits 按园区顺序提供储能映射参数，None 保留原始动作。
        joint_gru 使用 C-DDPG 的单 GRU 和单动作头，仅通过全局 Critic 更新。
        """
        if not 0 <= gate_global_weight <= 1:
            raise ValueError("gate_global_weight 必须在 [0, 1] 内")
        self.joint_gru = joint_gru
        if joint_gru:
            if storage_limits is not None:
                raise ValueError("C-DDPG 使用原始储能动作，不支持储能映射")
            shared_policy = True
        self.shared_policy = shared_policy
        self.gate_global_weight = gate_global_weight if use_gating and not shared_policy else 0.0
        self.gate_projection = gate_projection and not shared_policy
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        resolved_obs_dims = [state_dim] if obs_dims is None else list(obs_dims)
        resolved_action_dims = [action_dim] if action_dims is None else list(action_dims)
        if sum(resolved_obs_dims) != state_dim:
            raise ValueError(
                f"obs_dims 总和与 state_dim 不一致: {sum(resolved_obs_dims)} != {state_dim}"
            )
        if sum(resolved_action_dims) != action_dim:
            raise ValueError(
                "action_dims 总和与 action_dim 不一致: "
                f"{sum(resolved_action_dims)} != {action_dim}"
            )

        def build_actor() -> CentralizedGRUActor | StructuredCentralizedActor:
            """在线策略和目标策略采用相同结构，各自持有独立参数。"""
            if joint_gru:
                return CentralizedGRUActor(state_dim, action_dim, max_action)
            return StructuredCentralizedActor(
                resolved_obs_dims, resolved_action_dims, max_action=max_action,
                use_gating=use_gating, use_layer_norm=use_layer_norm,
                global_context=global_context, shared_policy=shared_policy,
            )

        self.actor = build_actor().to(self.device)
        self.actor_target = build_actor().to(self.device)
        self.actor_target.load_state_dict(self.actor.state_dict())
        if shared_policy:
            self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr_actor)
        else:
            self.backbone_optimizer = optim.Adam(self.actor.backbone.parameters(), lr=lr_actor)
            self.head_optimizers = [
                optim.Adam(self.actor.local_parameters(i), lr=lr_actor)
                for i in range(len(resolved_obs_dims))
            ]

        self.n_agents = len(resolved_obs_dims)
        if storage_limits is not None and (len(storage_limits) != self.n_agents or max_action != 1):
            raise ValueError("储能映射要求每园区一份配置且 max_action=1")
        self.storage_limits = storage_limits
        self.obs_dims = tuple(resolved_obs_dims)
        self.action_dims = tuple(resolved_action_dims)
        self.global_critic = Critic(state_dim, action_dim).to(self.device)
        self.global_critic_target = Critic(state_dim, action_dim).to(self.device)
        self.global_critic_target.load_state_dict(self.global_critic.state_dict())
        self.global_critic_optimizer = optim.Adam(self.global_critic.parameters(), lr=lr_critic)
        # 纯全局模式保留空容器以复用目标更新流程，不创建局部网络或优化器。
        local_dims = [] if shared_policy else list(zip(self.obs_dims, self.action_dims))
        self.critics = nn.ModuleList(
            Critic(obs_dim, local_action_dim)
            for obs_dim, local_action_dim in local_dims
        ).to(self.device)
        self.critic_targets = nn.ModuleList(
            Critic(obs_dim, local_action_dim)
            for obs_dim, local_action_dim in local_dims
        ).to(self.device)
        self.critic_targets.load_state_dict(self.critics.state_dict())
        self.critic_optimizers = [
            optim.Adam(critic.parameters(), lr=lr_critic) for critic in self.critics
        ]

        self.max_action = float(max_action)
        self.expl_noise_std = 0.1
        self.gamma = gamma
        self.tau = tau
        self.replay_buffer = ReplayBuffer(buffer_size)
        self.batch_size = batch_size

    def _joint_actions(
        self, states: torch.Tensor, actor: StructuredCentralizedActor | CentralizedGRUActor,
    ) -> torch.Tensor:
        """由在线或目标策略处理联合观测，按固定园区顺序拼接动作。"""
        if isinstance(actor, CentralizedGRUActor):
            return actor(states)
        return self._map_actions(states, torch.cat(actor.joint_actions(states), dim=-1))

    def _map_actions(self, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """对联合批次按末帧映射一次，保留 Actor 反向传播路径。"""
        if self.storage_limits is None:
            return actions
        obs = _last_frame(states).split(self.obs_dims, dim=-1)
        parts = actions.split(self.action_dims, dim=-1)
        return torch.cat([limit.map_action(x, u) for limit, x, u in
                          zip(self.storage_limits, obs, parts)], dim=-1)

    @torch.no_grad()
    def map_exploration(self, state: np.ndarray, action: np.ndarray) -> np.ndarray:
        """对单个联合窗口的随机或加噪动作映射，返回可直接执行和存入回放的动作。"""
        states = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)
        raw = torch.as_tensor(action, dtype=torch.float32).unsqueeze(0)
        return self._map_actions(states, raw)[0].numpy()

    @torch.no_grad()
    def select_local_action(
        self, observation: np.ndarray, agent_index: int,
        explore: bool = True, noise_scale: float | None = None,
    ) -> np.ndarray:
        """接收指定园区的单帧 [D] 或历史窗口 [T, D]，返回单个动作向量。"""
        if self.joint_gru:
            raise ValueError("C-DDPG 需要全部园区的联合观测，请调用 select_action")
        obs = torch.as_tensor(observation, dtype=torch.float32, device=self.device)
        if obs.ndim == 2:
            obs = obs.unsqueeze(0)
        action = self.actor(obs, agent_index).cpu().numpy().flatten()
        if explore:
            scale = self.expl_noise_std if noise_scale is None else float(noise_scale)
            action = action + np.random.normal(0, scale, size=action.shape)
        action = np.clip(action, -self.max_action, self.max_action).astype(np.float32)
        if self.storage_limits is not None:
            frame = _last_frame(obs).reshape(-1).cpu()
            return self.storage_limits[agent_index].map_action(frame, torch.from_numpy(action)).numpy()
        return action

    @torch.no_grad()
    def select_action(
        self,
        state: np.ndarray,
        explore: bool = True,
        noise_scale: float | None = None,
    ) -> np.ndarray:
        """
        接收所有园区的联合单帧或历史窗口，按策略配置聚合上下文并返回联合动作。

        ``noise_scale`` 未指定时使用默认探索噪声；为 0 时输出确定性动作。
        """
        state_t = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)  # (1, S)
        # Actor 的输出层已经包含 Tanh，此处不能再次压缩，否则动作范围会退化到约 [-0.76, 0.76]。
        # 探索噪声必须在可行域映射之前加入，否则会再次产生不可执行的请求。
        raw = self.actor(state_t) if self.joint_gru else torch.cat(self.actor.joint_actions(state_t), dim=-1)
        a = raw.cpu().numpy().flatten()
        if explore:
            actual_noise_scale = self.expl_noise_std if noise_scale is None else float(noise_scale)
            a = a + np.random.normal(0, actual_noise_scale, size=a.shape)
        a = np.clip(a, -self.max_action, self.max_action).astype(np.float32)
        return self.map_exploration(state, a) if self.storage_limits is not None else a

    def train(self) -> None:
        """拟合已启用的 Critic，再联合或分层更新 Actor；样本不足时跳过。"""
        if self.replay_buffer.size() < self.batch_size:
            return

        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)
        # 统一 dtype & device
        states = torch.as_tensor(states, dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(actions, dtype=torch.float32, device=self.device)
        rewards = torch.as_tensor(rewards, dtype=torch.float32, device=self.device)
        rewards = rewards.reshape(self.batch_size, self.n_agents)
        next_states = torch.as_tensor(next_states, dtype=torch.float32, device=self.device)
        dones = torch.as_tensor(dones, dtype=torch.float32, device=self.device).unsqueeze(1)      # (B,1)
        # Actor 保留历史窗口，Critic 只评价与动作和奖励对应的最后一帧。
        current = _last_frame(states)
        following = _last_frame(next_states)
        local_states = torch.split(current, self.obs_dims, dim=-1)
        local_actions = torch.split(actions, self.action_dims, dim=-1)
        local_next_states = torch.split(following, self.obs_dims, dim=-1)

        with torch.no_grad():
            next_actions = self._joint_actions(next_states, self.actor_target)
            local_next_actions = torch.split(next_actions, self.action_dims, dim=-1)
            global_target = rewards.sum(dim=1, keepdim=True) + (1.0 - dones) * self.gamma \
                * self.global_critic_target(following, next_actions)
            target_values = [
                rewards[:, i:i + 1] + (1.0 - dones) * self.gamma
                * target(local_next_states[i], local_next_actions[i])
                for i, target in enumerate(self.critic_targets)
            ]

        for critic, optimizer, target_q, critic_states, critic_actions in zip(
            [self.global_critic, *self.critics],
            [self.global_critic_optimizer, *self.critic_optimizers],
            [global_target, *target_values],
            [current, *local_states],
            [actions, *local_actions],
        ):
            critic_loss = nn.MSELoss()(critic(critic_states, critic_actions), target_q)
            optimizer.zero_grad(set_to_none=True)
            critic_loss.backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        if self.shared_policy:
            self._update_joint_actor(states)
        else:
            self._update_backbone(states)
            self._update_heads(states)

        # 软更新
        with torch.no_grad():
            for tp, p in zip(self.global_critic_target.parameters(), self.global_critic.parameters()):
                tp.lerp_(p, self.tau)
            for tp, p in zip(self.critic_targets.parameters(), self.critics.parameters()):
                tp.data.mul_(1 - self.tau).add_(self.tau * p.data)
            for tp, p in zip(self.actor_target.parameters(), self.actor.parameters()):
                tp.data.mul_(1 - self.tau).add_(self.tau * p.data)

    def _update_joint_actor(self, states: torch.Tensor) -> None:
        """用联合观测批次最大化全局 Q，允许梯度通过上下文回到所有园区的 GRU。"""
        self.actor_optimizer.zero_grad(set_to_none=True)
        self.global_critic.requires_grad_(False)
        try:
            actions = self._joint_actions(states, self.actor)
            loss = -self.global_critic(_last_frame(states), actions).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
            self.actor_optimizer.step()
        finally:
            self.global_critic.requires_grad_(True)
            self.actor_optimizer.zero_grad(set_to_none=True)

    def _update_backbone(self, states: torch.Tensor) -> None:
        """中心 Q 更新共享主干；states 为联合观测，头部及 Critic 参数保持固定。"""
        self.actor.zero_grad(set_to_none=True)
        self.global_critic.requires_grad_(False)
        self.actor.head.requires_grad_(False)
        self.actor.local_norms.requires_grad_(False)
        self.actor.fusions.requires_grad_(False)
        self.actor.action_heads.requires_grad_(False)
        try:
            # 门控参数固定，但保留门值对共享特征的导数，让全局梯度穿过融合层。
            actions = self._joint_actions(states, self.actor)
            loss = -self.global_critic(_last_frame(states), actions).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.backbone.parameters(), 1.0)
            self.backbone_optimizer.step()
        finally:
            self.actor.action_heads.requires_grad_(True)
            self.actor.fusions.requires_grad_(True)
            self.actor.head.requires_grad_(True)
            self.actor.local_norms.requires_grad_(True)
            self.global_critic.requires_grad_(True)
            self.backbone_optimizer.zero_grad(set_to_none=True)

    def _backward_local_policy(self, states: torch.Tensor) -> None:
        """对联合观测批次计算本地策略梯度，仅门控混合全局和本地 Q。

        调用前清空梯度并冻结主干和 Critic。所有园区使用同一次前向的动作，
        权重为零时跳过全局求导。这里只写入梯度，不执行参数更新。
        """
        local_obs = torch.split(states, self.obs_dims, dim=-1)
        actions = self.actor.joint_actions(states, isolate_local=True)
        if self.storage_limits is not None:
            actions = [limit.map_action(_last_frame(obs), action) for limit, obs, action in
                       zip(self.storage_limits, local_obs, actions)]
        weight = self.gate_global_weight
        if weight:
            # 每个门控只影响本园区动作，一次联合求导即可取得各自的偏导。
            # 限定求导参数，避免全局 Q 梯度进入 GRU、LayerNorm 和动作头。
            gate_groups = [list(fusion.gate.parameters()) for fusion in self.actor.fusions]
            gates = [p for group in gate_groups for p in group]
            global_loss = -self.global_critic(_last_frame(states), torch.cat(actions, dim=-1)).mean()
            global_grads = torch.autograd.grad(global_loss / self.n_agents, gates, retain_graph=True)

        # 各园区本地参数独立，损失求和保留每个园区原本的梯度尺度。
        local_loss = sum(
            -critic(_last_frame(obs), action).mean()
            for critic, obs, action in zip(self.critics, local_obs, actions)
        )
        local_loss.backward()
        if weight:
            # 各园区独立处理，防止某个园区的正内积抵消其他园区的梯度冲突。
            by_param = dict(zip(gates, global_grads))
            for group in gate_groups:
                local = [p.grad for p in group]
                shared = [by_param[p] for p in group]
                if self.gate_projection:
                    shared = _project_gate_gradients(local, shared)
                for local_grad, global_grad in zip(local, shared):
                    local_grad.lerp_(global_grad, weight)

    def _update_heads(self, states: torch.Tensor) -> None:
        """固定主干，按园区裁剪并更新本地参数，每个门控只执行一次 Adam 更新。"""
        self.actor.zero_grad(set_to_none=True)
        # 仅冻结主干参数，保留经过主干回传到本地 GRU 的梯度。
        self.actor.backbone.requires_grad_(False)
        self.critics.requires_grad_(False)
        self.global_critic.requires_grad_(False)
        try:
            self._backward_local_policy(states)
            for optimizer in self.head_optimizers:
                torch.nn.utils.clip_grad_norm_(optimizer.param_groups[0]["params"], 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
        finally:
            self.global_critic.requires_grad_(True)
            self.critics.requires_grad_(True)
            self.actor.backbone.requires_grad_(True)

    def add_to_replay_buffer(self, state, action, reward, next_state, done):
        """保存联合单帧 [S] 或定长窗口 [T, S]，同一回放池内的形状须一致。"""
        state = np.asarray(state, dtype=np.float32)
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        next_state = np.asarray(next_state, dtype=np.float32)
        if (state.shape != next_state.shape or state.ndim not in (1, 2)
                or state.size == 0 or state.shape[-1] != sum(self.obs_dims)):
            raise ValueError(f"联合观测形状错误: state={state.shape}, next_state={next_state.shape}")
        if self.replay_buffer.size() and state.shape != self.replay_buffer.buffer[-1][0].shape:
            raise ValueError("同一回放池中的观测窗口长度必须一致")
        reward = np.asarray(reward, dtype=np.float32).reshape(-1)
        if reward.size != self.n_agents:
            raise ValueError(
                f"reward 必须按园区顺序提供: expected={self.n_agents}, actual={reward.size}"
            )
        done = float(done)
        self.replay_buffer.add(state, action, reward, next_state, done)

    def save(self, directory: str = "./model_pth/ddpg") -> None:
        """保存共享 Actor、中心 Critic 和园区 Critic 权重；不保存优化器状态。"""
        save_dir = Path(directory)
        save_dir.mkdir(parents=True, exist_ok=True)
        torch.save(self.actor.state_dict(), save_dir / "actor.pth")
        if not self.shared_policy:
            torch.save(self.critics.state_dict(), save_dir / "critics.pth")
        torch.save(self.global_critic.state_dict(), save_dir / "global_critic.pth")
        # 两种上下文模式的权重形状完全相同，仅凭 state_dict 无法判断推理路径。
        (save_dir / "actor_config.json").write_text(
            json.dumps({"global_context": False if self.joint_gru else self.actor.global_context,
                        "shared_policy": self.shared_policy, "joint_gru": self.joint_gru,
                        "storage_limits": [asdict(limit) for limit in self.storage_limits or []]}),
            encoding="utf-8"
        )

    def load(self, directory: str = "./model_pth/ddpg") -> None:
        """加载相同园区配置的新结构权重并同步目标网络；旧架构须重新训练。"""
        save_dir = Path(directory)
        if not (save_dir / "global_critic.pth").is_file():
            raise FileNotFoundError("缺少 global_critic.pth，旧 DDPG 架构权重不兼容，请重新训练")
        config_path = save_dir / "actor_config.json"
        # 未保存模式的历史实验均使用本地特征。
        config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
        if config.get("joint_gru", False) != self.joint_gru:
            raise ValueError("模型结构不匹配，C-DDPG 需要 joint_gru=True")
        if config.get("shared_policy", False) != self.shared_policy:
            raise ValueError("模型结构不匹配，请按 actor_config.json 的 shared_policy 初始化 DDPGAgent")
        if not self.joint_gru:
            self.actor.global_context = self.actor_target.global_context = config.get("global_context", False)
        self.storage_limits = [StorageLimits(**spec) for spec in config.get("storage_limits", [])] or None
        self.actor.load_state_dict(
            torch.load(save_dir / "actor.pth", map_location=self.device, weights_only=True)
        )
        if not self.shared_policy:
            self.critics.load_state_dict(
                torch.load(save_dir / "critics.pth", map_location=self.device, weights_only=True)
            )
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.critic_targets.load_state_dict(self.critics.state_dict())
        self.global_critic.load_state_dict(
            torch.load(save_dir / "global_critic.pth", map_location=self.device, weights_only=True)
        )
        self.global_critic_target.load_state_dict(self.global_critic.state_dict())
