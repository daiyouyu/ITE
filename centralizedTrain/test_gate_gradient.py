"""用合成观测校验门控的双重价值引导，不执行优化器更新。"""

import unittest

import torch

from flcore.algorithm.DDPG import DDPGAgent, _project_gate_gradients


class GateGradientTest(unittest.TestCase):
    def test_projection(self) -> None:
        """验证跨参数投影保留正交分量，兼容同向、反向及本地梯度为零。"""
        for local, shared, expected in [
            ([1., 1.], [-3., 1.], [-2., 2.]),
            ([1., 1.], [-1., 3.], [-1., 3.]),
            ([1., 1.], [-1., -1.], [0., 0.]),
            ([0., 0.], [-1., 2.], [-1., 2.]),
        ]:
            result = _project_gate_gradients(
                list(torch.tensor(local).chunk(2)), list(torch.tensor(shared).chunk(2))
            )
            torch.testing.assert_close(torch.cat(result), torch.tensor(expected))

    def test_gradient_routing(self) -> None:
        """逐园区独立求导作为参照，覆盖混合权重、两个端点及无门控分支。"""
        torch.manual_seed(7)
        states = torch.randn(5, 8, 18)
        for enabled, weight, project in [
            (True, 0.3, True), (True, 0.3, False), (True, 0.0, True),
            (True, 1.0, True), (False, 0.3, True),
        ]:
            with self.subTest(enabled=enabled, weight=weight, project=project):
                agent = DDPGAgent(18, 5, obs_dims=[9, 9], action_dims=[2, 3], device="cpu",
                                  use_gating=enabled, gate_global_weight=weight, gate_projection=project)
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
                        if project:
                            # 独立拼成整条向量，按投影等价的局部损失系数计算参照梯度。
                            left = torch.cat([expected[p].flatten() for p in gates])
                            right = torch.cat([g.flatten() for g in torch.autograd.grad(
                                central, gates, retain_graph=True
                            )])
                            if left.dot(right) < 0:
                                central = central - left.dot(right) / (left.dot(left) + 1e-12) * local
                        mixed = (1 - weight) * local + weight * central
                        expected.update(zip(gates, torch.autograd.grad(mixed, gates)))
                    for param, grad in expected.items():
                        torch.testing.assert_close(param.grad, grad, atol=1e-7, rtol=1e-5)

    def test_invalid_weight(self) -> None:
        """拒绝超出凸组合范围的权重。"""
        for weight in (-0.1, 1.1, float("nan")):
            with self.assertRaises(ValueError):
                DDPGAgent(9, 2, gate_global_weight=weight)
