"""验证储能可行域和实际设备执行一致，不更新策略参数。"""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from flcore.algorithm.DDPG import DDPGAgent
from flcore.algorithm.storage_actions import StorageLimits
from flcore.train.train_common import MultiBatteryCoordinator, default_presets, flatten_obs, load_series_split


class StorageActionTest(unittest.TestCase):
    def test_bounds(self) -> None:
        """覆盖 SOC 上下界、非一小时步长对应的比例、非对称功率和爬坡。"""
        obs = torch.zeros(4, 9)
        obs[:, -1] = torch.tensor([0.1, 0.9, 0.5, 0.5])
        raw = torch.tensor([[1.], [-1.], [0.5], [-0.5]], requires_grad=True)
        battery = StorageLimits(0, 4, 4, 0.1, 0.9, 5, 3)
        mapped = battery.map_action(obs, raw)
        torch.testing.assert_close(mapped[:, 0], torch.tensor([0., 0., 0.15, -0.25]))
        mapped.sum().backward()
        torch.testing.assert_close(raw.grad[:, 0], torch.tensor([0., 0., 0.3, 0.5]))
        hydrogen = StorageLimits(0, 4, 2, 0.1, 0.9, 50, 30, 1)
        obs[2:, 4] = torch.tensor([0.5, -0.75])
        torch.testing.assert_close(hydrogen.map_action(obs, raw)[:, 0],
                                   torch.tensor([0., 0., 0.75, -0.75]))

    def test_clip_gradient(self) -> None:
        """合法指令保持原值，越界指令按方向裁剪，两个区域都能传递梯度。"""
        obs = torch.zeros(4, 9)
        obs[:, -1] = torch.tensor([0.1, 0.9, 0.5, 0.5])
        obs[2:, 4] = torch.tensor([0.5, -0.75])
        raw = torch.tensor([[0.8], [-0.8], [0.7], [-0.2]], requires_grad=True)
        hydrogen = StorageLimits(0, 4, 2, 0.1, 0.9, 50, 30, 1, clip=True)
        clipped = hydrogen.map_action(obs, raw)
        torch.testing.assert_close(clipped[:, 0], torch.tensor([0., 0., 0.7, -0.5]))
        clipped.sum().backward()
        torch.testing.assert_close(raw.grad, torch.ones_like(raw))

    def test_environment(self) -> None:
        self._check_environment(clip=False)

    def test_clip_environment(self) -> None:
        self._check_environment(clip=True)

    def _check_environment(self, clip: bool) -> None:
        """连续满功率、反向、随机及策略探索后，核对回放动作与实际执行功率。"""
        data = Path(__file__).resolve().parents[1] / "data" / "IES_data"
        series, *_ = load_series_split(data / "G_demand.csv", data / "H_demand.csv",
                                       train_days=1, test_days=0, train_start_date="2019-01-01")
        env = MultiBatteryCoordinator(series, rated_hydrogen_action=True, **default_presets().env_kwargs)
        self.addCleanup(env.close)
        limits = [StorageLimits.from_env(env.envs[name], clip=clip) for name in env.agents]
        options = dict(state_dim=36, action_dim=24, obs_dims=[9]*4, action_dims=[6]*4,
                       shared_policy=not clip, global_context=True, device="cpu")
        agent = DDPGAgent(storage_limits=limits, **options)
        rng = np.random.default_rng(5)
        for mode in range(3):
            obs, _ = env.reset()
            window = np.repeat(flatten_obs(list(obs.values()))[None], 8, axis=0)
            previous = 0.
            for t in range(24):
                raw = rng.uniform(-1, 1, 24).astype(np.float32)
                if mode == 0:
                    raw[::6] = -1 if t < 10 else 1
                action = (agent.select_action(window, noise_scale=0.3) if mode == 2
                          else agent.map_exploration(window, raw))
                self.assertEqual(action[6], 0.)
                if mode != 2:
                    np.testing.assert_array_equal(action.reshape(4, 6)[:, 1:], raw.reshape(4, 6)[:, 1:])
                obs, reward, _, _, infos = env.step(dict(zip(env.agents, action.reshape(4, 6))))
                for info in infos.values():
                    self.assertLess(info["battery_invalid_MWh"] + info["hydrogen_invalid_MWh"], 1e-5)
                power = infos["agent_3"]["h2_signed_power_MW"]
                # 直接裁剪遵循环境的单步约束，储量耗尽时设备可强制停机。
                if not clip:
                    self.assertLessEqual(abs(power - previous), 1.500001)
                self.assertLessEqual(abs(power), 3.000001)
                previous = power
                following = np.vstack((window[1:], flatten_obs(list(obs.values()))))
                agent.add_to_replay_buffer(window, action, list(reward.values()), following, t == 23)
                np.testing.assert_array_equal(agent.replay_buffer.buffer[-1][1], action)
                window = following
        with tempfile.TemporaryDirectory() as directory:
            agent.save(directory)
            restored = DDPGAgent(**options)
            restored.load(directory)
            self.assertEqual(restored.storage_limits, limits)
            states = torch.from_numpy(window[None])
            online = restored._joint_actions(states, restored.actor)
            target = restored._joint_actions(states, restored.actor_target)
            torch.testing.assert_close(online, target)
            torch.testing.assert_close(online[0], torch.from_numpy(agent.select_action(window, explore=False)))
            online.sum().backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in restored.actor.parameters()))
