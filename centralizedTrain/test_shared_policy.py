"""用异构园区合成数据验证纯全局策略，不执行训练或参数更新。"""

import tempfile
import unittest
from pathlib import Path

import torch

from flcore.algorithm.DDPG import DDPGAgent


class SharedPolicyTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(17)
        self.options = dict(state_dim=16, action_dim=5, obs_dims=[7, 9], action_dims=[2, 3],
                            shared_policy=True, global_context=True, device="cpu")
        self.agent = DDPGAgent(**self.options)
        self.states = torch.randn(4, 8, 16)

    def test_joint_gradient(self) -> None:
        """确认每个参数仅归属一次，单个园区动作依赖另一园区的 GRU。"""
        agent = self.agent
        actor = agent.actor
        self.assertEqual((len(actor.local_norms), len(actor.fusions)), (1, 1))
        self.assertEqual((len(agent.critics), len(agent.critic_targets)), (0, 0))
        params = agent.actor_optimizer.param_groups[0]["params"]
        self.assertCountEqual(list(map(id, params)), list(map(id, actor.parameters())))
        actions = actor.joint_actions(self.states)
        self.assertEqual([a.size(-1) for a in actions], [2, 3])
        cross = torch.autograd.grad(actions[0].sum(), actor.head[1].weight_ih_l0, retain_graph=True)
        self.assertGreater(cross[0].norm().item(), 0)
        loss = -agent.global_critic(self.states[:, -1], torch.cat(actions, -1)).mean()
        for grad in torch.autograd.grad(loss, params):
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad.norm().item(), 0)

    def test_inference(self) -> None:
        """共享门控分别记录不同园区的门值，重载时无需本地 Critic 文件。"""
        agent = self.agent
        action = agent.select_action(self.states[0].numpy(), explore=False)
        gates = torch.stack(agent.actor.last_gates)
        self.assertEqual(gates.shape, (2, 128))
        self.assertFalse(torch.equal(gates[0], gates[1]))
        with tempfile.TemporaryDirectory() as directory:
            agent.save(directory)
            self.assertFalse((Path(directory) / "critics.pth").exists())
            restored = DDPGAgent(**self.options)
            restored.load(directory)
            target = restored._joint_actions(self.states[:1], restored.actor_target)
            torch.testing.assert_close(target[0], torch.from_numpy(action))
