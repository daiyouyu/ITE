"""验证跨园区特征聚合、梯度隔离及在线推理，不执行训练。"""

import tempfile
import unittest

import torch

from flcore.algorithm.DDPG import DDPGAgent


class GlobalContextTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(23)
        self.agent = DDPGAgent(36, 24, obs_dims=[9] * 4, action_dims=[6] * 4,
                               global_context=True, device="cpu")
        self.states = torch.randn(3, 8, 36)

    def test_mean_and_isolation(self) -> None:
        """独立计算全局均值，验证联合前向和本地反传使用同一特征值。"""
        actor = self.agent.actor
        x = self.states.requires_grad_()
        actions = actor.joint_actions(x)
        isolated = actor.joint_actions(x, isolate_local=True)
        local = [actor.local_norms[i](actor.head[i](obs)[1][-1])
                 for i, obs in enumerate(x.chunk(4, dim=-1))]
        context = sum(actor.shared_norm(actor.backbone(h)) for h in local) / 4
        for i in range(4):
            expected = actor.action_heads[i](actor.fusions[i](local[i], context))
            torch.testing.assert_close(actions[i], expected)
            torch.testing.assert_close(isolated[i], expected)

        full = torch.autograd.grad(actions[0].sum(), x)[0]
        own = torch.autograd.grad(isolated[0].sum(), x)[0]
        torch.testing.assert_close(own[..., :9], full[..., :9])
        self.assertEqual(own[..., 9:].count_nonzero().item(), 0)
        for grad in full.chunk(4, dim=-1):
            self.assertGreater(grad.norm().item(), 0)

    def test_policy_gradients(self) -> None:
        """验证门控投影与聚合路径兼容，本地反传不写入冻结主干。"""
        agent = self.agent
        agent.global_critic.requires_grad_(False)
        agent.critics.requires_grad_(False)
        agent.actor.backbone.requires_grad_(False)
        agent._backward_local_policy(self.states)
        self.assertTrue(all(p.grad is None for p in agent.actor.backbone.parameters()))
        for i in range(4):
            for param in agent.actor.local_parameters(i):
                self.assertTrue(torch.isfinite(param.grad).all())

    def test_inference_and_reload(self) -> None:
        """验证联合观测推理、缺少其他园区时的报错和模型模式恢复。"""
        agent = self.agent
        window = self.states[0].numpy()
        action = agent.select_action(window, explore=False)
        with self.assertRaises(ValueError):
            agent.select_local_action(window[:, :9], 0, explore=False)
        with tempfile.TemporaryDirectory() as directory:
            agent.save(directory)
            restored = DDPGAgent(36, 24, obs_dims=[9] * 4, action_dims=[6] * 4, device="cpu")
            restored.load(directory)
            self.assertTrue(restored.actor.global_context and restored.actor_target.global_context)
            target = restored._joint_actions(self.states[:1], restored.actor_target)
            torch.testing.assert_close(target[0], torch.from_numpy(action))
