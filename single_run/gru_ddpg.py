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
    """时序 Actor 共用的回放、探索和单步 MLP Critic 更新逻辑。"""

    actor_cls: type[nn.Module]

    def __init__(self, obs_dim: int, action_dim: int, device: torch.device,
                 lr_actor: float, lr_critic: float, gamma: float, tau: float,
                 batch_size: int, buffer_size: int, sequence_length: int):
        self.device = device
        self.actor = self.actor_cls(obs_dim, action_dim).to(device)
        self.critic = Critic(obs_dim, action_dim).to(device)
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
        """先抽回合再抽连续窗口，仅用末步奖励和终止标记计算 TD 目标。"""
        eligible = [ep for ep in self.episodes if len(ep) >= self.length]
        windows = []
        for index in np.random.randint(len(eligible), size=self.batch_size):
            episode = eligible[index]
            start = np.random.randint(len(episode) - self.length + 1)
            windows.append(tuple(zip(*episode[start:start + self.length])))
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
        """Actor 读取完整观测序列，MLP Critic 只评估窗口末步的状态和动作。"""
        if self.size < max(self.batch_size, self.length) or not any(
                len(ep) >= self.length for ep in reversed(self.episodes)):
            return
        obs, actions, rewards, next_obs, dones = self.sample()
        state = obs[:, -1]
        with torch.no_grad():
            next_action = self.target_actor(next_obs)
            future = self.target_critic(next_obs[:, -1], next_action)
            target = rewards[:, -1:] + self.gamma * (1 - dones[:, -1:]) * future

        loss = nn.functional.mse_loss(self.critic(state, actions[:, -1]), target)
        self.critic_opt.zero_grad()
        loss.backward()
        self.critic_opt.step()

        actor_loss = -self.critic(state, self.actor(obs)).mean()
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
