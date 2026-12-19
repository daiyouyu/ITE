"""参照 async-ITE 的 GRUModel 和 GRUDDPG，使用单园区连续序列回放。"""
from copy import deepcopy
from collections import deque

import numpy as np
import torch
from torch import nn

from flcore.Model import Critic


class Actor(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int):
        super().__init__()
        self.head = nn.GRU(obs_dim, 128, batch_first=True)
        self.layer_norm = nn.LayerNorm(128)
        self.base = nn.Sequential(nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 128),
                                  nn.ReLU(), nn.Linear(128, action_dim))
        self.foot = nn.Sequential(nn.Tanh())

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        _, hidden = self.head(obs)
        return self.foot(self.base(self.layer_norm(hidden[-1])))


class RecurrentDDPG:
    """各策略共用的回放、探索和更新逻辑，默认使用单步 MLP Critic。"""

    actor_cls: type[nn.Module]
    critic_cls: type[nn.Module] = Critic
    sequence_critic = False

    def __init__(self, obs_dim: int, action_dim: int, device: torch.device,
                 lr_actor: float, lr_critic: float, gamma: float, tau: float,
                 batch_size: int, buffer_size: int, sequence_length: int):
        self.device = device
        self.actor = self.actor_cls(obs_dim, action_dim).to(device)
        self.critic = self.critic_cls(obs_dim, action_dim).to(device)
        self.target_actor = deepcopy(self.actor)
        self.target_critic = deepcopy(self.critic)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr_actor)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=lr_critic)
        self.gamma, self.tau = gamma, tau
        self.batch_size, self.length = batch_size, sequence_length
        self.episodes: deque[list[tuple]] = deque()
        self.capacity = buffer_size
        self.size = 0
        self.updates = 0

    def remember(self, obs: np.ndarray, action: np.ndarray, reward: float,
                 next_obs: np.ndarray, done: bool) -> None:
        """按终止标记分回合存储转移，超容量时淘汰最早的完整回合。"""
        if not self.episodes or self.episodes[-1][-1][-1]:
            self.episodes.append([])
        self.episodes[-1].append((obs, action, reward, next_obs, done))
        self.size += 1
        while self.size > self.capacity and len(self.episodes) > 1:
            self.size -= len(self.episodes.popleft())

    def sample(self) -> tuple[torch.Tensor, ...]:
        """等概率抽取目标时刻，历史不足时重复本回合首帧，返回固定长度的批量序列。"""
        episodes = list(self.episodes)
        # 按实际步数抽样，避免尚未结束的短回合被过度采样。
        offsets = np.cumsum([0] + [len(ep) for ep in episodes])
        targets = np.random.randint(self.size, size=self.batch_size)
        indices = np.searchsorted(offsets, targets, side="right") - 1
        windows = []
        for index, end in zip(indices, targets - offsets[indices]):
            episode = episodes[index]
            history = episode[max(0, end + 1 - self.length):end + 1]
            padded = [episode[0]] * (self.length - len(history)) + history
            obs, actions, rewards, next_obs, dones = zip(*padded)
            # 下一窗口从当前窗口左移一帧得到，避免填充区提前出现第 2 帧。
            next_window = obs[1:] + (next_obs[-1],)
            windows.append((obs, actions, rewards, next_window, dones))
        return tuple(torch.as_tensor(np.asarray(field, dtype=np.float32), device=self.device)
                     for field in zip(*windows))

    @torch.no_grad()
    def act(self, history: deque, noise: float = 0.) -> np.ndarray:
        """根据当前回合的观测历史输出动作，开头不足一窗时重复首帧。"""
        window = [history[0]] * (self.length - len(history)) + list(history)
        obs = torch.as_tensor(np.stack(window), device=self.device)
        action = self.actor(obs.unsqueeze(0))[0].cpu().numpy()
        if noise:
            action += np.random.normal(0., noise, action.shape)
        return action.clip(-1., 1.)

    def update(self) -> None:
        """按 Critic 类型评估完整序列或末步，仅窗口末步的奖励和终止标记参与 TD 目标。"""
        if self.size < self.batch_size:
            return
        obs, actions, rewards, next_obs, dones = self.sample()
        state = obs if self.sequence_critic else obs[:, -1]
        replay_action = actions if self.sequence_critic else actions[:, -1]
        with torch.no_grad():
            next_action = self.target_actor(next_obs)
            if self.sequence_critic:
                # 下一状态窗口左移一帧，历史动作同步左移，仅末步由目标策略生成。
                next_action = torch.cat((actions[:, 1:], next_action.unsqueeze(1)), dim=1)
            future = self.target_critic(next_obs if self.sequence_critic else next_obs[:, -1], next_action)
            target = rewards[:, -1:] + self.gamma * (1 - dones[:, -1:]) * future

        loss = nn.functional.mse_loss(self.critic(state, replay_action), target)
        self.critic_opt.zero_grad()
        loss.backward()
        self.critic_opt.step()

        policy_action = self.actor(obs)
        if self.sequence_critic:
            # 历史动作固定为回放值，只通过当前决策向 Actor 传递梯度。
            policy_action = torch.cat((actions[:, :-1], policy_action.unsqueeze(1)), dim=1)
        actor_loss = -self.critic(state, policy_action).mean()
        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()
        with torch.no_grad():
            for source, dest in ((self.actor, self.target_actor), (self.critic, self.target_critic)):
                for param, target_param in zip(source.parameters(), dest.parameters()):
                    target_param.lerp_(param, self.tau)
        self.updates += 1


class GRUDDPG(RecurrentDDPG):
    actor_cls = Actor


class GRUCritic(nn.Module):
    """沿用 async-ITE 的 GRUModel.Critic 层次与参数名，便于互载同维度权重。"""

    def __init__(self, obs_dim: int, action_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.gru = nn.GRU(obs_dim + action_dim, hidden_dim, batch_first=True)
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, 256),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
        )

    def forward(self, obs: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """将时间对齐的状态与动作逐帧拼接，返回窗口末步的 Q 值 [B,1]。"""
        _, hidden = self.gru(torch.cat((obs, actions), dim=-1))
        return self.net(self.layer_norm(hidden[-1]))


class DualGRUDDPG(GRUDDPG):
    """Actor 处理观测历史，Critic 处理同一窗口的观测与动作历史。"""

    critic_cls = GRUCritic
    sequence_critic = True
