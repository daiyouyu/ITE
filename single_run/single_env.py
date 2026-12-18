"""独立园区调度，仅与外网结算。"""
import numpy as np
from gymnasium import spaces

from flcore.Env.multi_env import BatteryEnvSingle
from flcore.train.train_common import default_presets


class SingleParkEnv(BatteryEnvSingle):
    def __init__(self, park: int, series: dict, scales: dict[str, float]):
        """按从 1 开始的园区编号选择设备，训练和测试共用训练集尺度。"""
        config = default_presets(compact_actions=True).env_kwargs.copy()
        count = config.pop("n_agents")
        if not 1 <= park <= count:
            raise ValueError(f"园区编号应在 1 到 {count} 之间")
        config.update(config.pop("per_agent_kwargs")[f"agent_{park - 1}"])
        self.series = series
        self.scales = scales
        super().__init__(episode_len=len(series["P"]), **config)
        self.action_names = tuple(k for k in self.action_names if k not in ("sell", "buy"))
        self.action_space = spaces.Box(-1., 1., (len(self.action_names),), dtype=np.float32)
        # 原观测第 8 项为市场成交价，保留其后的储能状态。
        space = self.observation_space
        self.observation_space = spaces.Box(np.delete(space.low, 7), np.delete(space.high, 7))

    def _make_obs(self, market_price: float = 0.) -> np.ndarray:
        return np.delete(super()._make_obs(), 7)

    def _inject(self) -> None:
        fields = ("G_L", "H_L", "R", "P", "sin_h", "cos_h", "R_solar", "R_wind")
        self.set_exogenous(*(float(self.series[k][self._t]) for k in fields), **self.scales)

    def reset(self, seed: int | None = None, options: dict | None = None) -> tuple:
        super().reset(seed=seed)
        self._inject()
        return self._make_obs(), {}

    def _storage_value(self) -> float:
        """按本项目回合末规则，仅对超过初始库存的可回收电量计价。"""
        if self.storage_type == "battery" and self.es_enabled:
            energy = (self._soc - self.soc_init) * self.E * self.eta_dis
        elif self.storage_type == "hydrogen":
            energy = (self._hsoc - self.h2_soc_init) * self.E_h2 * self.eta_fc_e
        else:
            return 0.
        return max(0., energy) * self.terminal_electricity_value

    def step(self, action: np.ndarray) -> tuple:
        """执行设备动作，返回下一时刻观测、奖励、终止标记和当步成本明细。"""
        if self._t >= self.episode_len:
            raise RuntimeError("回合已结束，请先 reset")
        obs, _, done, truncated, info = super().step(action)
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
