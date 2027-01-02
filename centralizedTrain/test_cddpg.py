"""C-DDPG 联合策略、训练更新和模型恢复测试。"""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from flcore.algorithm.DDPG import DDPGAgent


class CentralizedDDPGTest(unittest.TestCase):
    def test_joint_policy(self) -> None:
        """检查联合窗口与单帧输入，以及四园区是否共享同一条时序编码路径。"""
        agent = DDPGAgent(36, 24, obs_dims=[9]*4, action_dims=[6]*4, joint_gru=True, device="cpu")
        self.assertEqual(len(agent.critics), 0)
        self.assertIsNone(agent.storage_limits)
        self.assertEqual(sum(isinstance(m, torch.nn.GRU) for m in agent.actor.modules()), 1)
        window = torch.randn(3, 8, 36, requires_grad=True)
        actions = agent.actor(window)
        self.assertEqual(actions.shape, (3, 24))
        self.assertTrue((actions.abs() <= 1).all())
        grad, = torch.autograd.grad(actions[0, :6].sum(), window)
        self.assertGreater(grad[0, 0, -9:].abs().sum().item(), 0)
        self.assertEqual(grad[1:].abs().sum().item(), 0)
        torch.testing.assert_close(agent.actor(window[:, -1]), agent.actor(window[:, -1:]))
        with self.assertRaises(ValueError):
            agent.select_local_action(np.zeros(9), 0)

    def test_update_and_reload(self) -> None:
        """回放联合样本后检查在线及目标网络更新，确认保存后可恢复确定性动作。"""
        options = dict(state_dim=36, action_dim=24, obs_dims=[9]*4, action_dims=[6]*4,
                       batch_size=4, joint_gru=True, device="cpu")
        agent = DDPGAgent(**options)
        rng = np.random.default_rng(42)
        for _ in range(4):
            state = rng.normal(size=(8, 36)).astype(np.float32)
            agent.add_to_replay_buffer(state, agent.select_action(state, explore=False),
                                       [-1., -2., -3., -4.], state, False)
        networks = [agent.actor, agent.actor_target, agent.global_critic, agent.global_critic_target]
        before = [next(net.parameters()).detach().clone() for net in networks]
        agent.train()
        for net, previous in zip(networks, before):
            self.assertFalse(torch.equal(next(net.parameters()), previous))
        with tempfile.TemporaryDirectory() as folder:
            agent.save(folder)
            self.assertFalse((Path(folder) / "critics.pth").exists())
            restored = DDPGAgent(**options)
            restored.load(folder)
            np.testing.assert_allclose(restored.select_action(state, explore=False),
                                       agent.select_action(state, explore=False))
