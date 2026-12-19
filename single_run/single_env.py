"""独立园区调度，仅与外网结算。"""
import numpy as np
from gymnasium import spaces

from flcore.Env.multi_env import BatteryEnvSingle
from flcore.train.train_common import default_presets


class SingleParkEnv(BatteryEnvSingle):
    def __init__(self, park: int | str, series: dict, scales: dict[str, float]):
        """按从 1 开始的园区编号选择设备，训练和测试共用训练集尺度。"""
        config = default_presets(compact_actions=True).env_kwargs.copy()
        count = config.pop("n_agents")
        parks = config.pop("per_agent_kwargs")
        self.dual_storage = park == "single"
        if self.dual_storage:
            # 保留园区 1 的电池和供能机组，只引入园区 4 的氢系统参数。
            config.update(parks["agent_0"])
            hydrogen_keys = (
                "E_h2_MWh", "P_el_max_MW", "P_fc_max_MW", "h2_ramp_MW_per_hour",
                "eta_el", "eta_fc_e", "eta_fc_heat", "h2_soc_min", "h2_soc_max",
                "h2_soc_init", "h2_operating_cost_per_MWh", "hydrogen_invalid_action_cost_per_MWh",
            )
            config.update({key: parks["agent_3"][key] for key in hydrogen_keys})
        elif isinstance(park, int) and 1 <= park <= count:
            config.update(parks[f"agent_{park - 1}"])
        else:
            raise ValueError(f"园区应为 single 或 1 到 {count} 之间的编号")
        self.series = series
        self.scales = scales
        super().__init__(episode_len=len(series["P"]), **config)
        self.action_names = tuple(k for k in self.action_names if k not in ("sell", "buy"))
        if self.dual_storage:
            self.action_names += ("HES",)
        self.action_space = spaces.Box(-1., 1., (len(self.action_names),), dtype=np.float32)
        # 原观测第 8 项为市场成交价，保留其后的储能状态。
        space = self.observation_space
        low, high = np.delete(space.low, 7), np.delete(space.high, 7)
        if self.dual_storage:
            low = np.append(low, np.float32(0))
            high = np.append(high, np.float32(1))
        self.observation_space = spaces.Box(low, high)

    def _make_obs(self, market_price: float = 0.) -> np.ndarray:
        obs = np.delete(super()._make_obs(), 7)
        if self.dual_storage:
            # 第 5 项记录爬坡所需的上一时刻氢功率，电池 SOC 后追加储氢 SOC。
            obs[4] = self._h2_signed_power / max(self.P_el_max, self.P_fc_max)
            obs = np.append(obs, np.float32(self._hsoc))
        return obs

    def _inject(self) -> None:
        fields = ("G_L", "H_L", "R", "P", "sin_h", "cos_h", "R_solar", "R_wind")
        self.set_exogenous(*(float(self.series[k][self._t]) for k in fields), **self.scales)

    def reset(self, seed: int | None = None, options: dict | None = None) -> tuple:
        super().reset(seed=seed)
        self._inject()
        return self._make_obs(), {}

    def _storage_value(self) -> float:
        """按本项目回合末规则，仅对超过初始库存的可回收电量计价。"""
        energy = 0.0
        if self.storage_type == "battery" and self.es_enabled:
            energy += max(0., self._soc - self.soc_init) * self.E * self.eta_dis
        if self.storage_type == "hydrogen" or self.dual_storage:
            energy += max(0., self._hsoc - self.h2_soc_init) * self.E_h2 * self.eta_fc_e
        return energy * self.terminal_electricity_value

    def step(self, action: np.ndarray) -> tuple:
        """执行设备动作，返回下一时刻观测、奖励、终止标记和当步成本明细。"""
        if self._t >= self.episode_len:
            raise RuntimeError("回合已结束，请先 reset")
        obs, _, done, truncated, info = super().step(action)
        if self.dual_storage:
            info["storage_type"] = "battery_hydrogen"
        buy = max(0., info["net_power_MW"]) * self.dt
        grid = buy * info["grid_price"]
        heat = max(0., info["net_heat"]) * 360 * self.dt
        total = info["local_cost"] + grid + heat
        penalty = info["battery_invalid_action_cost"] + info["hydrogen_invalid_action_cost"]
        residual = self._storage_value() if done else 0.
        info.update(grid_buy_MWh=buy, surplus_dump_MWh=max(0., -info["net_power_MW"]) * self.dt,
                    grid_cost=grid, heat_cost=heat, total_cost=total, terminal_storage_value=residual)
        if not done:
            self._inject()
            obs = self._make_obs()
        return obs, -(total + penalty - residual) / 1000., done, truncated, info
