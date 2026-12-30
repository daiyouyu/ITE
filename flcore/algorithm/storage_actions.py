"""从回放观测计算储能可行域，在线和目标策略共用，不读取环境的实时状态。"""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from flcore.Env.multi_env import BatteryEnvSingle


@dataclass(frozen=True)
class StorageLimits:
    """功率单位 MW，容量单位 MWh，ramp 为单步有符号功率最大变化量。"""

    index: int
    charge: float = 0.0
    discharge: float = 0.0
    soc_min: float = 0.0
    soc_max: float = 1.0
    charge_per_soc: float = 0.0
    discharge_per_soc: float = 0.0
    ramp: float | None = None
    clip: bool = False

    @classmethod
    def from_env(cls, env: "BatteryEnvSingle", *, clip: bool = False) -> "StorageLimits":
        """提取固定设备参数；紧凑动作缺少储能时跳过，禁用占位动作置零。"""
        names = env.action_names
        if "HES" in names:
            if not env.rated_hydrogen_action:
                raise ValueError("氢储能映射需要 rated_hydrogen_action=True")
            return cls(names.index("HES"), env.P_el_max, env.P_fc_max,
                       env.h2_soc_min, env.h2_soc_max, env.E_h2 / (env.eta_el * env.dt),
                       env.E_h2 * env.eta_fc_e / env.dt, env.h2_ramp * env.dt, clip=clip)
        if "BES" in names and env.es_enabled:
            return cls(names.index("BES"), env.Pmax, env.Pmax, env.soc_min, env.soc_max,
                       env.E / (env.eta_ch * env.dt), env.E * env.eta_dis / env.dt, clip=clip)
        return cls(next((i for i, name in enumerate(names) if name in ("storage", "BES")), -1), clip=clip)

    def _safe_peak(self, budget: torch.Tensor, rated: float) -> torch.Tensor:
        """按剩余能量折算峰值，为氢设备后续按最大爬坡速率降至零预留能量。"""
        budget = budget.clamp_min(0)
        # 直接裁剪只复现当前步的设备限制，不为未来降功率额外压缩可行区间。
        if self.clip or self.ramp is None or self.ramp >= rated:
            return budget.clamp_max(rated)
        # 连续 n 步按 ramp 降功率所需预算为 n*p - ramp*n*(n-1)/2。
        n = ((1 + 8 * budget / self.ramp).sqrt() - 1).div(2).floor() + 1
        return (budget / n + self.ramp * (n - 1) / 2).clamp_max(rated)

    def map_action(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """把 [-1,1] 指令映射为可执行的额定功率比例，正放负充，其他通道不变。

        obs 仅取当前帧 [..., D]。若爬坡限制强制持续运行，零动作对应最接近
        待机的可行功率。异常历史状态下若约束冲突，优先保护储量边界。
        """
        if self.index < 0:
            return action
        mapped = action.clone()
        if not self.charge:
            mapped[..., self.index] = 0
            return mapped
        soc = obs[..., -1]
        low = -self._safe_peak((self.soc_max - soc) * self.charge_per_soc, self.charge)
        high = self._safe_peak((soc - self.soc_min) * self.discharge_per_soc, self.discharge)
        if self.ramp is not None:
            previous = obs[..., 4] * max(self.charge, self.discharge)
            low, high = ((previous - self.ramp).clamp(low, high),
                         (previous + self.ramp).clamp(low, high))
        raw = action[..., self.index].clamp(-1, 1)
        if self.clip:
            # 正负功率额定值可能不同，按边界自身的方向还原归一化比例。
            lower = low / torch.where(low >= 0, self.discharge, self.charge)
            upper = high / torch.where(high >= 0, self.discharge, self.charge)
            clipped = raw.clamp(lower, upper)
            # 前向严格使用可执行指令，反向用直通估计避免越界后梯度恒为零。
            mapped[..., self.index] = clipped.detach() + (raw - raw.detach())
            return mapped
        idle = torch.zeros_like(raw).clamp(low, high)
        power = idle + raw * torch.where(raw >= 0, high - idle, idle - low)
        mapped[..., self.index] = torch.where(power >= 0, power / self.discharge, power / self.charge)
        return mapped
