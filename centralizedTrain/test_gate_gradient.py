"""用合成观测校验门控的双重价值引导，不执行优化器更新。"""

import unittest

import torch

from flcore.algorithm.DDPG import DDPGAgent


class GateGradientTest(unittest.TestCase):
    def test_gradient_routing(self) -> None:
        """逐园区独立求导作为参照，覆盖混合权重、两个端点及无门控分支。"""
        torch.manual_seed(7)
        states = torch.randn(5, 8, 18)
        for enabled, weight in [(True, 0.3), (True, 0.0), (True, 1.0), (False, 0.3)]:
            with self.subTest(enabled=enabled, weight=weight):
                agent = DDPGAgent(18, 5, obs_dims=[9, 9], action_dims=[2, 3], device="cpu",
                                  use_gating=enabled, gate_global_weight=weight)
                actor = agent.actor
                actor.backbone.requires_grad_(False)
                agent.critics.requires_grad_(False)
                agent.global_critic.requires_grad_(False)
                agent._backward_local_policy(states)
                self.assertTrue(all(p.grad is None for p in actor.backbone.parameters()))

                obs = states.chunk(2, dim=-1)
                actions = [actor(x, i) for i, x in enumerate(obs)]
                for i, action in enumerate(actions):
                    local = -agent.critics[i](obs[i][:, -1], action).mean()
                    params = actor.local_parameters(i)
                    expected = dict(zip(params, torch.autograd.grad(local, params, retain_graph=True)))
                    if enabled:
                        # 只保留本园区动作的计算图，独立验证全局 Q 对第 i 个门控的贡献。
                        joint = torch.cat([a if j == i else a.detach() for j, a in enumerate(actions)], -1)
                        central = -agent.global_critic(states[:, -1], joint).mean() / 2
                        gates = list(actor.fusions[i].gate.parameters())
                        mixed = (1 - weight) * local + weight * central
                        expected.update(zip(gates, torch.autograd.grad(mixed, gates)))
                    for param, grad in expected.items():
                        torch.testing.assert_close(param.grad, grad, atol=1e-7, rtol=1e-5)

    def test_invalid_weight(self) -> None:
        """拒绝超出凸组合范围的权重。"""
        for weight in (-0.1, 1.1, float("nan")):
            with self.assertRaises(ValueError):
                DDPGAgent(9, 2, gate_global_weight=weight)
