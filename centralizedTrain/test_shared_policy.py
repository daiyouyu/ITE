"""用异构园区合成数据验证纯全局策略，不执行训练或参数更新。"""

import tempfile
import unittest
from pathlib import Path

import torch

from flcore.algorithm.DDPG import DDPGAgent
from flcore.Model import StructuredCentralizedActor


def serial_actions(
    actor: StructuredCentralizedActor, states: torch.Tensor, isolate: bool,
) -> list[torch.Tensor]:
    """按原串行算法逐园区调用主干，作为批量路径的数值参照。"""
    encoded = [actor._encode(obs, i) for i, obs in enumerate(states.split(actor.obs_dims, -1))]
    context = torch.stack([z for _, z in encoded]).mean(0)
    actions = []
    for i, (h, z) in enumerate(encoded):
        x = context if actor.global_context else z
        if actor.global_context and isolate:
            x = context.detach() + (z - z.detach()) / len(encoded)
        action = actor._decode(h, x, i)
        actions.append(action.squeeze(0) if states.ndim == 1 else action)
    return actions


class SharedPolicyTest(unittest.TestCase):
    def test_serial_equivalence(self) -> None:
        """比较异构四园区的动作、在线门值以及全部输入和参数梯度。"""
        torch.manual_seed(25)
        for shared, context, isolate in [(True, True, False), (True, False, False),
                                         (False, True, True), (False, False, False)]:
            with self.subTest(shared=shared, context=context, isolate=isolate):
                actor = StructuredCentralizedActor(
                    [6, 7, 8, 9], [2, 3, 4, 5], shared_policy=shared, global_context=context,
                ).double()
                states = torch.randn(5, 8, 30, dtype=torch.float64, requires_grad=True)
                expected = torch.cat(serial_actions(actor, states, isolate), -1)
                calls = []
                modules = [actor.backbone, actor.shared_norm]
                if shared:
                    modules.extend([actor.local_norms[0], actor.fusions[0].gate])
                hooks = [m.register_forward_hook(lambda module, inputs, out: calls.append(module))
                         for m in modules]
                try:
                    actual = torch.cat(actor.joint_actions(states, isolate_local=isolate), -1)
                finally:
                    for hook in hooks:
                        hook.remove()
                self.assertCountEqual(calls, modules)
                torch.testing.assert_close(actual, expected)
                weights = torch.randn_like(actual)
                inputs = [states, *actor.parameters()]
                ref = torch.autograd.grad((expected * weights).sum(), inputs)
                result = torch.autograd.grad((actual * weights).sum(), inputs)
                torch.testing.assert_close(result, ref)
                with torch.no_grad():
                    for obs in (states[0, 0], states[0, :1], states[:1]):
                        reference = serial_actions(actor, obs, isolate)
                        gates = torch.stack(actor.last_gates)
                        torch.testing.assert_close(actor.joint_actions(obs), reference)
                        torch.testing.assert_close(torch.stack(actor.last_gates), gates)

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
