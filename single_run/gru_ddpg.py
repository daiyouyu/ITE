"""参照 async-ITE 的 GRUModel 和 GRUDDPG，使用单园区连续序列回放。"""
from copy import deepcopy
from collections import deque

import numpy as np
import torch
from torch import nn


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


class Critic(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int):
        super().__init__()
        self.gru = nn.GRU(obs_dim + action_dim, 256, batch_first=True)
        self.layer_norm = nn.LayerNorm(256)
        self.net = nn.Sequential(nn.Linear(256, 256), nn.Linear(256, 256),
                                 nn.ReLU(), nn.Linear(256, 1))

    def forward(self, obs: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        _, hidden = self.gru(torch.cat((obs, actions), dim=-1))
        return self.net(self.layer_norm(hidden[-1]))


class GRUDDPG:
    def __init__(self, obs_dim: int, action_dim: int, device: torch.device,
                 lr_actor: float, lr_critic: float, gamma: float, tau: float,
                 batch_size: int, buffer_size: int, sequence_length: int):
        self.device = device
        self.actor = Actor(obs_dim, action_dim).to(device)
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
        """样本充足后更新双网络和软目标，历史动作保持为实际执行值。"""
        if self.size < max(self.batch_size, self.length) or not any(
                len(ep) >= self.length for ep in reversed(self.episodes)):
            return
        obs, actions, rewards, next_obs, dones = self.sample()
        with torch.no_grad():
            next_action = self.target_actor(next_obs).unsqueeze(1)
            shifted = torch.cat((actions[:, 1:], next_action), dim=1)
            future = self.target_critic(next_obs, shifted)
            target = rewards[:, -1:] + self.gamma * (1 - dones[:, -1:]) * future

        loss = nn.functional.mse_loss(self.critic(obs, actions), target)
        self.critic_opt.zero_grad()
        loss.backward()
        self.critic_opt.step()

        policy = torch.cat((actions[:, :-1], self.actor(obs).unsqueeze(1)), dim=1)
        actor_loss = -self.critic(obs, policy).mean()
        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()
        with torch.no_grad():
            for source, dest in ((self.actor, self.target_actor), (self.critic, self.target_critic)):
                for param, target_param in zip(source.parameters(), dest.parameters()):
                    target_param.lerp_(param, self.tau)
        self.updates += 1
