"""将已有 DDPGAgent 的单分支模式接入单园区训练循环。"""
from collections import deque

import numpy as np

from flcore.algorithm.DDPG import DDPGAgent


class SingleDDPG(DDPGAgent):
    length = 1
    updates = 0

    def act(self, history: deque, noise: float = 0.) -> np.ndarray:
        return self.select_action(history[-1], explore=noise > 0, noise_scale=noise)

    def remember(self, obs: np.ndarray, action: np.ndarray, reward: float,
                 next_obs: np.ndarray, done: bool) -> None:
        self.add_to_replay_buffer(obs, action, reward, next_obs, done)

    def update(self) -> None:
        """样本达到批量大小后才计入实际更新次数。"""
        if self.replay_buffer.size() >= self.batch_size:
            self.train()
            self.updates += 1
