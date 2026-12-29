"""验证双分支归一化和参数归属，不运行环境或更新模型权重。"""

import unittest

import torch

from flcore.algorithm.DDPG import DDPGAgent


class LayerNormTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.agent = DDPGAgent(18, 12, obs_dims=[9, 9], action_dims=[6, 6], device="cpu")
        self.obs = torch.randn(4, 8, 9)

    def test_fusion_inputs(self) -> None:
        """放大主干输出，检查实际送入门控的两路特征仍具有受控尺度。"""
        for actor in (self.agent.actor, self.agent.actor_target):
            self.assertFalse(actor.shared_norm.elementwise_affine)
            inputs = []
            scale = actor.backbone.register_forward_hook(lambda _, args, out: out * 100_000)
            capture = actor.fusions[0].register_forward_pre_hook(lambda _, args: inputs.append(args))
            try:
                with torch.no_grad():
                    action = actor(self.obs, 0)
            finally:
                scale.remove()
                capture.remove()
            self.assertTrue(torch.isfinite(action).all())
            self.assertEqual(len(inputs), 1)
            for branch in inputs[0]:
                torch.testing.assert_close(branch.mean(-1), torch.zeros(4), atol=1e-5, rtol=0)
                torch.testing.assert_close(branch.norm(dim=-1), torch.full((4,), 128**0.5),
                                           atol=0.02, rtol=0)

    def test_local_ownership(self) -> None:
        """验证园区归一化参数仅归属本地优化器，反向传播不影响其他园区。"""
        actor = self.agent.actor
        optimizers = [*self.agent.head_optimizers, self.agent.backbone_optimizer]
        for i, norm in enumerate(actor.local_norms):
            for param in norm.parameters():
                owners = [j for j, opt in enumerate(optimizers)
                          if any(p is param for group in opt.param_groups for p in group["params"])]
                self.assertEqual(owners, [i])
        actor(self.obs, 0).square().mean().backward()
        for param in actor.local_norms[0].parameters():
            self.assertTrue(torch.isfinite(param.grad).all())
            self.assertGreater(param.grad.norm().item(), 0)
        self.assertTrue(all(p.grad is None for p in actor.local_norms[1].parameters()))
