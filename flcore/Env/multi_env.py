# -*- coding: utf-8 -*-
import gymnasium as gym
from gymnasium import spaces
import numpy as np
from typing import Dict, List


class BatteryEnvSingle(gym.Env):
    """
    单智能体电池+锅炉简化环境（不再持有全时序数据）
    - 每一步的外生量 L、R、P、sin_h、cos_h 由协调器在 step 前注入
    - 子环境只维护本智能体的内部状态：SOC、随机数、等
    """
    metadata = {"render_modes": []}

    def __init__(self,
                 dt_hours=1.0,
                 E_bat_MWh=15.0,
                 P_bat_max_MW=10.0,
                 eta_ch=0.95, eta_dis=0.95,
                 soc_min=0.1, soc_max=0.9, soc_init=0.1,
                 deg_cost_per_MW=2,
                 penalty_soc=0.0,
                 episode_len=24,  # 由协调器传全局长度
                 obs_norm=True,  # 仍保留，便于后续扩展
                 # 锅炉参数
                 boiler_E=2,
                 boiler_a=0.0405,
                 boiler_b=200,
                 boiler_c=75,
                 cf=0.001,
                 # chp参数
                 CHP_a=0.72,
                 CHP_b=0.405,
                 CHP_c=0.108,
                 CHP_d=229.2,
                 CHP_e=171.9,
                 CHP_f=75,
                 # HB参数
                 P_HB_e_h=15,
                 P_HB_e_l=0,
                 seed: int | None = None,
                 es_enabled: bool = True,
                 chp_enabled: bool = True,
                 battery_invalid_action_cost_per_MWh: float = 0.0,
                 hydrogen_invalid_action_cost_per_MWh: float = 0.0,
                 storage_type: str = "battery",
                 E_h2_MWh: float = 72.0,
                 P_el_max_MW: float = 3.0,
                 P_fc_max_MW: float = 3.0,
                 eta_el: float = 0.70,
                 eta_fc_e: float = 0.50,
                 eta_fc_heat: float = 0.30,
                 h2_soc_min: float = 0.10,
                 h2_soc_max: float = 0.90,
                 h2_soc_init: float = 0.10,
                 h2_operating_cost_per_MWh: float = 5.0,
                 h2_ramp_MW_per_hour: float = 1.5,
                 terminal_electricity_value_per_MWh: float = 200.0,
                 compact_actions: bool = False,
                 tpb_enabled: bool = True,
                 hb_enabled: bool = True,
                 rated_hydrogen_action: bool = False,
                 ):
        super().__init__()
        self.dt = float(dt_hours)
        self.E = float(E_bat_MWh)
        self.Pmax = float(P_bat_max_MW)
        self.es_enabled = bool(es_enabled)
        if storage_type not in {"battery", "none", "hydrogen"}:
            raise ValueError("storage_type 必须为 battery、none 或 hydrogen")
        self.storage_type = storage_type
        self.E_h2 = float(E_h2_MWh)
        self.P_el_max = float(P_el_max_MW)
        self.P_fc_max = float(P_fc_max_MW)
        self.eta_el = float(eta_el)
        self.eta_fc_e = float(eta_fc_e)
        self.eta_fc_heat = float(eta_fc_heat)
        self.h2_soc_min = float(h2_soc_min)
        self.h2_soc_max = float(h2_soc_max)
        self.h2_soc_init = float(h2_soc_init)
        self.h2_operating_cost = float(h2_operating_cost_per_MWh)
        self.h2_ramp = float(h2_ramp_MW_per_hour)
        self.rated_hydrogen_action = rated_hydrogen_action
        self.terminal_electricity_value = float(terminal_electricity_value_per_MWh)
        self.hydrogen_invalid_action_cost_per_MWh = float(hydrogen_invalid_action_cost_per_MWh)
        if not all(np.isfinite(v) and v > 0 for v in (self.E_h2, self.P_el_max, self.P_fc_max)):
            raise ValueError("储氢容量、电解槽及燃料电池功率必须为有限正数")
        if not (0 < self.eta_el <= 1 and 0 < self.eta_fc_e <= 1
                and 0 <= self.eta_fc_heat <= 1 - self.eta_fc_e):
            raise ValueError("氢系统效率必须满足能量守恒")
        if not (0 <= self.h2_soc_min < self.h2_soc_max <= 1
                and self.h2_soc_min <= self.h2_soc_init <= self.h2_soc_max):
            raise ValueError("储氢初始比例及上下限无效")
        if not np.isfinite(self.h2_operating_cost) or self.h2_operating_cost < 0:
            raise ValueError("氢系统运行成本必须为有限非负数")
        if not np.isfinite(self.h2_ramp) or self.h2_ramp <= 0:
            raise ValueError("氢系统爬坡速率必须为有限正数")
        if not np.isfinite(self.terminal_electricity_value) or self.terminal_electricity_value < 0:
            raise ValueError("回合末储能残值单价必须为有限非负数")
        if not np.isfinite(self.hydrogen_invalid_action_cost_per_MWh) or self.hydrogen_invalid_action_cost_per_MWh < 0:
            raise ValueError("氢系统无效动作处罚必须为有限非负数")
        self.chp_enabled = bool(chp_enabled)
        self.tpb_enabled = bool(tpb_enabled)
        self.hb_enabled = bool(hb_enabled)
        self.P_es = 0.0
        self.eta_ch, self.eta_dis = float(eta_ch), float(eta_dis)
        self.soc_min, self.soc_max = float(soc_min), float(soc_max)
        self.soc_init = float(soc_init)
        if not all(np.isfinite(value) and value > 0 for value in (self.dt, self.E, self.Pmax)):
            raise ValueError("储能时间步长、容量及最大功率必须为有限正数")
        if not all(np.isfinite(value) and 0 < value <= 1 for value in (self.eta_ch, self.eta_dis)):
            raise ValueError("充放电效率必须在 (0, 1] 内")
        if not (0 <= self.soc_min < self.soc_max <= 1) or not np.isfinite(self.soc_init):
            raise ValueError("SOC 上下限必须满足 0 <= soc_min < soc_max <= 1，初始值必须有限")
        self.deg_c = float(deg_cost_per_MW)
        self.penalty_soc = float(penalty_soc)
        self.battery_invalid_action_cost_per_MWh = float(battery_invalid_action_cost_per_MWh)
        if not np.isfinite(self.battery_invalid_action_cost_per_MWh) or self.battery_invalid_action_cost_per_MWh < 0:
            raise ValueError("储能无效动作单位处罚必须为有限非负数")
        self.obs_norm = bool(obs_norm)

        # 锅炉参数
        self.boiler_e = boiler_E
        self.cf = cf
        self.boiler_a = boiler_a
        self.boiler_b = boiler_b
        self.boiler_c = boiler_c

        # CHP参数
        self.CHP_a = CHP_a
        self.CHP_b = CHP_b
        self.CHP_c = CHP_c
        self.CHP_d = CHP_d
        self.CHP_e = CHP_e
        self.CHP_f = CHP_f

        # HB参数
        self.P_HB_e_h = P_HB_e_h
        self.P_HB_e_l = P_HB_e_l

        # 时序（由协调器控制，这里只作回合步计数）
        self.episode_len = int(episode_len)
        self._t = 0
        self._soc = float(self.soc_init)
        self._hsoc = self.h2_soc_init
        self._h2_signed_power = 0.0
        self.P_el = 0.0
        self.P_fc_e = 0.0
        self.P_fc_h = 0.0

        # 随机性（每个 agent 独立 RNG）
        self._rng = np.random.default_rng(seed)
        self.cco2 = 0.0712
        # 外生量占位（由协调器在每步注入）
        self._exog = {"G_L": 0.0, "H_L": 0.0, "R": 0.0, "P": 0.0, "sin_h": 0.0,
                      "cos_h": 0.0, "R_solar": 0.0, "R_wind": 0.0}
        # 三个尺度用于观测归一化（简化：交由协调器预归一化更合理；这里保留不强依赖）
        self._G_L_scale = 1.0
        self._H_L_scale = 1.0
        self._R_scale = 1.0
        self._P_scale = 1.0

        # 动作/观测空间
        storage_action = {"hydrogen": "HES", "battery": "BES", "none": "storage"}[self.storage_type]
        full_actions = (storage_action, "TPB", "CHP", "HB", "sell", "buy")
        available = (
            self.storage_type == "hydrogen" or (self.storage_type == "battery" and self.es_enabled),
            self.tpb_enabled, self.chp_enabled, self.hb_enabled, True, True,
        )
        self.action_names = tuple(
            name for name, enabled in zip(full_actions, available) if enabled or not compact_actions
        )
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(len(self.action_names),), dtype=np.float32)
        self.observation_space = spaces.Box(
            low=np.array([0.0, 0.0, 0.0, -10.0, -1.0, -1.0, -1.0, -1e6, 0.0], dtype=np.float32),
            high=np.array([2.0, 2.0, 2.0, 10000.0, 1.0, 1.0, 1.0, 1e6, 1.0], dtype=np.float32))

    # 由协调器调用，注入本步外生量和（可选）归一化尺度
    def set_exogenous(self, G_L, H_L, R, P, sin_h, cos_h, R_solar=0.0, R_wind=0.0, G_L_scale=1.0, H_L_scale=1.0,
                      R_scale=1.0, P_scale=1.0):
        self._exog = {
            "G_L": float(G_L),
            "H_L": float(H_L),
            "R": float(R),
            "P": float(P),
            "sin_h": float(sin_h),
            "cos_h": float(cos_h),
            "R_solar": float(R_solar),
            "R_wind": float(R_wind)
        }

        self._G_L_scale = max(1e-6, float(G_L_scale))
        self._H_L_scale = max(1e-6, float(H_L_scale))
        self._R_scale = max(1e-6, float(R_scale))
        self._P_scale = max(1e-6, float(P_scale))

    def _make_obs(self, market_price: float = 0.0):
        G_L = self._exog["G_L"] / self._G_L_scale if self.obs_norm else self._exog["G_L"]
        H_L = self._exog["H_L"] / self._H_L_scale if self.obs_norm else self._exog["H_L"]
        R = self._exog["R"] / self._R_scale if self.obs_norm else self._exog["R"]
        P = self._exog["P"] / self._P_scale if self.obs_norm else self._exog["P"]
        return np.array([
            G_L,
            H_L,
            R,
            P,
            # 保留爬坡所需的上一步功率；不用原成交量槽位，避免增加观测维度。
            self._h2_signed_power / max(self.P_el_max, self.P_fc_max)
            if self.storage_type == "hydrogen" else 0.0,
            self._exog["sin_h"],
            self._exog["cos_h"],
            float(market_price),
            # u_i,t：本园区当前储能比例；无储能园区为 0。
            self._hsoc if self.storage_type == "hydrogen" else (
                self._soc if self.storage_type == "battery" and self.es_enabled else 0.0),
        ], dtype=np.float32)

    def reset(self, seed=None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._t = 0
        self.P_es = 0.0
        self._soc = float(np.clip(self.soc_init, self.soc_min, self.soc_max))
        self._hsoc = self.h2_soc_init
        self._h2_signed_power = 0.0
        self.P_el = 0.0
        self.P_fc_e = 0.0
        self.P_fc_h = 0.0
        # 注意：协调器会在 reset 之后立刻 set_exogenous(t=0) 再读取观测
        return self._make_obs(0.0), {}

    def step(self, action: np.ndarray):
        action = np.asarray(action)
        if action.shape != self.action_space.shape:
            raise ValueError(f"动作形状应为 {self.action_space.shape}，收到 {action.shape}")
        controls = dict(zip(self.action_names, np.clip(action, -1.0, 1.0)))
        # 读取当步外生量（由协调器注入）
        G_L = self._exog["G_L"];
        H_L = self._exog["H_L"];
        R = self._exog["R"];
        P = self._exog["P"]
        R_solar = self._exog["R_solar"]
        R_wind = self._exog["R_wind"]

        # 1) 根据园区设备类型执行储能动作
        battery_action = float(controls.get("BES", 0.0))
        hydrogen_action = float(controls.get("HES", 0.0))
        self.P_el = self.P_fc_e = self.P_fc_h = 0.0
        if self.storage_type == "battery":
            self._soc_block(battery_action)
        else:
            self.P_es = 0.0
        # 两套储能独立控制。原氢储能园区沿用历史倍率，双储能园区按额定功率请求。
        if "HES" in controls:
            self._hydrogen_block(hydrogen_action)

        battery_requested_MW = battery_action * self.Pmax if self.es_enabled and self.storage_type == "battery" else 0.0
        battery_invalid_MWh = abs(battery_requested_MW + self.P_es) * self.dt
        battery_invalid_action_cost = battery_invalid_MWh * self.battery_invalid_action_cost_per_MWh
        hydrogen_requested_MW = hydrogen_action * (self.P_fc_max if hydrogen_action >= 0 else self.P_el_max)
        hydrogen_actual_MW = self.P_fc_e - self.P_el
        hydrogen_invalid_MWh = abs(hydrogen_requested_MW - hydrogen_actual_MW) * self.dt
        hydrogen_invalid_action_cost = hydrogen_invalid_MWh * self.hydrogen_invalid_action_cost_per_MWh
        # 锅炉动作
        P_boiler_e = self._boiler_block(float(controls["TPB"])) if self.tpb_enabled else 0.0
        # CHP动作
        P_CHP_e, P_CHP_h = self._CHP_block(float(controls.get("CHP", -1.0)))
        # HB动作
        P_HB_h = self._HB_block(float(controls["HB"])) if self.hb_enabled else 0.0

        # 电力结算
        net_power = G_L - R + self.P_es + self.P_el - self.P_fc_e - P_CHP_e - P_boiler_e  # MW
        # 热力结算
        net_heat = H_L - P_CHP_h - P_HB_h - self.P_fc_h

        # 本地成本（不含购售电；电费由协调器做市场结算）
        soc_cost = self.deg_c * abs(self.P_es)  # 折旧
        h2_cost = self.h2_operating_cost * (self.P_el + self.P_fc_e) * self.dt
        ##锅炉
        boiler_cost, co2_boiler = self._boiler_cost(P_boiler_e) if self.tpb_enabled else (0.0, 0.0)
        ##CHP成本
        CHP_cost, co2_CHP = self._CHP_cost(P_CHP_e, P_CHP_h)
        ##HB成本
        HB_cost, co2_HB = self._HB_cost(P_HB_h) if self.hb_enabled else (0.0, 0.0)
        co2_cost = co2_CHP + co2_HB + co2_boiler
        a_boiler = boiler_cost / (P_boiler_e + 0.0000001)
        a_CHP = CHP_cost / ((P_CHP_h + P_CHP_e) + 0.0000001)
        a_HB = HB_cost / (P_HB_h + 0.0000001)
        # 奖励仅先返回“本地项”，最终奖励由协调器：-(电力结算+本地项)
        local_cost = soc_cost + h2_cost + boiler_cost + CHP_cost + HB_cost
        reward_placeholder = 0.0  # 真正 reward 由协调器重算

        # 推进内部计步
        self._t += 1
        done = (self._t >= self.episode_len)

        obs_next = self._make_obs()
        info = {
            "G_demand": G_L,
            "P_boiler_e": P_boiler_e,
            "P_CHP_e": P_CHP_e,
            "p_bat": -self.P_es,
            "battery_requested_MW": battery_requested_MW,
            "battery_invalid_MWh": battery_invalid_MWh,
            "battery_invalid_action_cost": battery_invalid_action_cost,
            "hydrogen_invalid_MWh": hydrogen_invalid_MWh,
            "hydrogen_invalid_action_cost": hydrogen_invalid_action_cost,
            "storage_type": self.storage_type,
            "P_el": self.P_el,
            "P_fc_e": self.P_fc_e,
            "P_fc_h": self.P_fc_h,
            "h2_soc": self._hsoc if "HES" in controls else 0.0,
            "h2_signed_power_MW": self._h2_signed_power if "HES" in controls else 0.0,
            "h2_cost": h2_cost,
            "terminal_storage_value": 0.0,
            "H_demand": H_L,
            "P_CHP_h": P_CHP_h,
            "P_HB_h": P_HB_h,
            'R_solar': R_solar,
            'R_wind': R_wind,
            "soc": self._soc if self.storage_type == "battery" and self.es_enabled else 0.0,
            "newpower_gen": R,
            "grid_price": P,
            "net_power_MW": net_power,  # 给协调器做市场清算
            "net_heat": net_heat,
            "CHP_cost": CHP_cost,
            "HB_cost": HB_cost,
            "soc_cost": soc_cost,
            "boiler_cost": boiler_cost,
            "local_cost": local_cost,  # 便于协调器直接叠加
            "co2_cost": co2_cost
        }
        # 独立园区只执行设备调度，不生成供需申报和报价。
        if "sell" not in controls and "buy" not in controls:
            return obs_next, float(reward_placeholder), bool(done), False, info

        # === 子环境决定：是否售电 / 售电报价（成本×1.1） / 购买外部电价 ===
        # 单位成本近似：以“用于供电的出力”作为分母做加权
        p_dis = max(0.0, -self.P_es) + self.P_fc_e
        gen = max(0.0, P_boiler_e) + max(0.0, P_CHP_e)  # 锅炉出力
        R_gen = max(0.0, R)
        R_cost = max(0.0, R_gen * 5)
        denom = max(1e-9, p_dis + gen + R_gen)

        a_sell = float(controls["sell"])
        a_buy = float(controls["buy"])
        # 供需声明（MW）
        demand_MW = max(0.0, net_power)  # >0 需要购电
        offer_MW = max(0.0, -net_power) * 0.8  # <0 可对外售电
        # 当没有有效“可供电能”时，直接声明不卖，避免 unit_cost 除 0
        if offer_MW <= 1e-6 or denom <= 1e-3:
            ask_price = None
        else:
            # 单位成本：$/MWh，防爆夹紧（也可用 P 的区间）
            unit_cost = (soc_cost + h2_cost + boiler_cost + R_cost) / max(1e-3, denom)
            markup = 1.0 + 0.5 * (a_sell + 1.0) / 2.0  # 1.0~1.5
            ask_price = float(np.clip(unit_cost * markup, 0.2 * P, 1.5 * P))

        if demand_MW <= 1e-6:
            need_price = None  # 外部电网价格（$/MWh），作为保底补足价
        else:
            markup = 0.8 * (a_buy + 1.0) / 2.0
            need_price = float(np.clip(P * markup, 0.0, P))

        info.update({
            # === 市场撮合所需 ===
            "offer_MW": offer_MW,  # 可售电量（MW）
            "ask_price": ask_price,  # 售电报价（$/MWh）
            "need_price": need_price,
            "demand_MW": demand_MW,  # 购电需求（MW）
        })
        return obs_next, float(reward_placeholder), bool(done), False, info

    def _soc_block(self, a: float) -> None:
        """按动作更新实际功率及 SOC，无返回值。

        a 为归一化动作：正值放电、负值充电、零为待机，越界值裁至 [-1, 1]。
        内部 P_es 保持正充负放，info 中 p_bat 正放负充。
        实际功率受额定功率、SOC 和时间步长约束；禁用储能时保持 SOC 不变。
        """
        if not np.isfinite(a):
            raise ValueError("储能动作必须为有限数值")
        self.P_es = 0.0
        if not self.es_enabled:
            return
        requested_power = float(np.clip(a, -1.0, 1.0)) * self.Pmax
        if requested_power < 0.0:
            # 电网侧充电能量乘效率后才进入电池，避免长时间步充电越界。
            charge_limit = max(0.0, (self.soc_max - self._soc) * self.E / (self.eta_ch * self.dt))
            self.P_es = min(-requested_power, charge_limit)
            self._soc += self.P_es * self.eta_ch * self.dt / self.E
        elif requested_power > 0.0:
            # 向负荷供电需要从电池扣除更多能量，因此可用出力需乘放电效率。
            discharge_limit = max(0.0, (self._soc - self.soc_min) * self.E * self.eta_dis / self.dt)
            self.P_es = -min(requested_power, discharge_limit)
            self._soc += self.P_es * self.dt / (self.eta_dis * self.E)
        self._soc = float(np.clip(self._soc, self.soc_min, self.soc_max))

    def _hydrogen_block(self, action: float) -> None:
        """执行互斥的制氢/燃料电池动作，并按氢的化学能更新储量。

        负动作请求电解槽耗电，正动作请求燃料电池发电；返回值为空。
        储量以 MWh_H2 计，实际功率受设备额定值和储罐边界共同限制。
        """
        if not np.isfinite(action):
            raise ValueError("氢储能动作必须为有限数值")
        requested_power = action * (self.P_fc_max if action >= 0 else self.P_el_max)
        if self.storage_type == "hydrogen" and not self.rated_hydrogen_action:
            requested_power *= 4  # 保持原园区 4 的历史实验口径。
        # 氢系统含气体、热管理和辅助设备；按系统级爬坡假设限制相邻小时出力变化。
        # 有符号功率跨过零点时也受相同约束，电池则不施加这一限制。
        ramp_width = self.h2_ramp * self.dt
        signed_power = float(np.clip(requested_power,
                                     self._h2_signed_power - ramp_width,
                                     self._h2_signed_power + ramp_width))
        if signed_power < 0:
            headroom = (self.h2_soc_max - self._hsoc) * self.E_h2
            self.P_el = min(-signed_power, headroom / (self.eta_el * self.dt))
            self._hsoc += self.P_el * self.eta_el * self.dt / self.E_h2
        elif signed_power > 0:
            available = (self._hsoc - self.h2_soc_min) * self.E_h2
            self.P_fc_e = min(signed_power, available * self.eta_fc_e / self.dt)
            chemical_power = self.P_fc_e / self.eta_fc_e
            # 余热与电能来自同一份氢化学能，不再计入原有 CHP 出力。
            self.P_fc_h = chemical_power * self.eta_fc_heat
            self._hsoc -= chemical_power * self.dt / self.E_h2
        self._h2_signed_power = self.P_fc_e - self.P_el
        self._hsoc = float(np.clip(self._hsoc, self.h2_soc_min, self.h2_soc_max))

    def _boiler_block(self, a_norm: float):
        u = (float(np.clip(a_norm, -1.0, 1.0)) + 1.0) / 2.0  # u∈[0,1]
        p_gen = u * self.boiler_e
        return p_gen

    def _boiler_cost(self, P):

        a = self.boiler_a
        b = self.boiler_b
        c = self.boiler_c
        boiler_cost = a * P * P + b * P + c
        k_Boiler = 0.008
        cco2_cost = k_Boiler * boiler_cost * self.cco2

        return boiler_cost, cco2_cost

    # 定义热电联产模块
    def _CHP_block(self, a_norm: float) -> tuple[float, float]:
        """将归一化动作转换为电、热出力；无 CHP 时均返回零。"""
        if not self.chp_enabled:
            return 0.0, 0.0
        # 定义参数
        P_CHP_e_h = 8
        P_CHP_e_l = 0
        P_CHP_h_h = 3
        P_CHP_h_l = 0

        alpha_CHP = 1.5
        # 获取动作
        u = (float(np.clip(a_norm, -1.0, 1.0)) + 1.0) / 2.0  # u∈[0,1]
        P_CHP_e = u * (P_CHP_e_h - P_CHP_e_l) + P_CHP_e_l
        P_CHP_h = alpha_CHP * P_CHP_e
        return P_CHP_e, P_CHP_h

    def _CHP_cost(self, CHP_e: float, CHP_h: float) -> tuple[float, float]:
        """按电、热出力计算 CHP 成本和碳成本；缺失设备不计固定成本。"""
        if not self.chp_enabled:
            return 0.0, 0.0
        a = self.CHP_a
        b = self.CHP_b
        c = self.CHP_c
        d = self.CHP_d
        e = self.CHP_e
        f = self.CHP_f
        k_CHP = 0.005
        CHP_cost = a * CHP_e * CHP_e + b * CHP_h * CHP_h + c * CHP_e * CHP_h + d * CHP_e + e * CHP_h + f
        cco2_cost = k_CHP * CHP_e * self.cco2
        return CHP_cost + cco2_cost, cco2_cost

    # 定义热泵模块
    def _HB_block(self, a_norm: float):

        # 获取动作
        u = (float(np.clip(a_norm, -1.0, 1.0)) + 1.0) / 2.0  # u∈[0,1]
        P_HB_h = u * (self.P_HB_e_h - self.P_HB_e_l) + self.P_HB_e_l
        return P_HB_h

    def _HB_cost(self, HB_h):
        a = 0.0171
        b = 190.5
        c = 75
        k_HB = 0.008
        HB_cost = a * HB_h * HB_h + b * HB_h + c
        cco2_cost = HB_h * k_HB * self.cco2
        return HB_cost + cco2_cost, cco2_cost

    def render(self):
        pass


class MultiBatteryCoordinator(gym.Env):
    """
    多智能体协调器（统一发放 L/R/P/sin/cos）
    - reset(): 返回 {agent_id: obs}
    - step(action_dict): 收集各子环境的 net_power_MW、本地成本，统一做“电力结算”后再给奖励
    - 这里先按“外网电价直接结算”占位；你后续可替换为内部市场出清（式14/15）
    """

    def __init__(self, series: Dict[str, np.ndarray],
                 n_agents: int,
                 per_agent_kwargs,
                 *,
                 observation_scales: dict[str, float] | None = None,
                 **single_kwargs):
        super().__init__()
        self.n_agents = int(n_agents)
        self.agents: List[str] = [f"agent_{i}" for i in range(self.n_agents)]

        # ===== 全局外生数据（同一份价格与负荷，可后续改为每园区不同 =====
        # series: {'L':..., 'R':..., 'P':..., 'sin_h':..., 'cos_h':...}
        self.series = series
        self.T = len(self.series[0]["P"])
        self.t = 0

        # 归一化尺度（统一由协调器计算并下发）
        scale_fields = ("G_L", "H_L", "R", "P")
        if observation_scales is None:
            observation_scales = {field: max(1.0, float(np.percentile(self.series[0][field], 99)))
                                  for field in scale_fields}
        if set(observation_scales) != set(scale_fields) or any(
            not np.isfinite(value) or value <= 0 for value in observation_scales.values()
        ):
            raise ValueError("观测归一化尺度必须包含 G_L、H_L、R、P 的有限正数")
        self.observation_scales = dict(observation_scales)

        # 创建 N 个独立子环境（不再传入 series）
        # episode_len 用全局 T 或你训练时的滑窗长度
        # == 构造每个 agent 自己的子环境（支持覆盖参数） ==
        per_agent_kwargs = per_agent_kwargs or {}
        self.envs: Dict[str, BatteryEnvSingle] = {}
        for aid in self.agents:
            local = dict(single_kwargs)  # 默认参数
            local.update(per_agent_kwargs.get(aid, {}))  # 逐 agent 覆盖
            self.envs[aid] = BatteryEnvSingle(
                episode_len=self.T,
                **local,
                seed=np.random.randint(1, 10_000_000)
            )

        # 动作/观测空间字典
        self.observation_spaces: Dict[str, spaces.Box] = {aid: env.observation_space for aid, env in self.envs.items()}
        self.action_spaces: Dict[str, spaces.Box] = {aid: env.action_space for aid, env in self.envs.items()}

    def _inject_exogenous_to_all(self, t: int):
        for i, (aid, env) in enumerate(self.envs.items()):
            G_L = float(self.series[i]["G_L"][t])
            H_L = float(self.series[i]['H_L'][t])
            R = float(self.series[i]["R"][t])
            R_solar = float(self.series[i]["R_solar"][t])
            R_wind = float(self.series[i]["R_wind"][t])
            P = float(self.series[i]["P"][t])
            sin_h = float(self.series[i]["sin_h"][t])
            cos_h = float(self.series[i]["cos_h"][t])
            env.set_exogenous(G_L, H_L, R, P, sin_h, cos_h, R_solar, R_wind,
                              G_L_scale=self.observation_scales["G_L"],
                              H_L_scale=self.observation_scales["H_L"],
                              R_scale=self.observation_scales["R"],
                              P_scale=self.observation_scales["P"])

    def reset(self, seed=None, options=None):
        self.t = 0
        obs = {}
        # 先 reset 子环境，再注入 t=0 的外生量并重取观测
        for aid, env in self.envs.items():
            env.reset(seed=(None if seed is None else (seed + hash(aid) % 9973)))
        self._inject_exogenous_to_all(self.t)
        for aid, env in self.envs.items():
            obs[aid] = env._make_obs(0.0)
        return obs, {}

    def step(self, actions: Dict[str, np.ndarray]):
        # 注入当前时刻外生量
        self._inject_exogenous_to_all(self.t)

        # 先让每个子环境物理推进，得到“净功率”和本地成本
        obs_tmp, info_tmp, term_tmp, trunc_tmp = {}, {}, {}, {}
        for aid, env in self.envs.items():
            a = actions.get(aid, np.zeros(env.action_space.shape, dtype=np.float32))
            o, _, term, trunc, info = env.step(a)  # 奖励先忽略，由本层统一计算
            obs_tmp[aid] = o
            info_tmp[aid] = info
            term_tmp[aid] = term
            trunc_tmp[aid] = trunc

        # ==== 电力结算（协调器只做撮合；报价/是否出售由子环境info给出） ====
        dt_h = next(iter(self.envs.values())).dt

        # 1) 收集买卖与报价
        sellers = []  # (ask_price, aid, offer_MW)
        buyers = []  # (aid, demand_MW)
        tmp = {aid: {
            "buy_MWh": 0.0, "sell_MWh": 0.0, "cash_trade": 0.0, "check": 0
        } for aid in self.agents}

        for aid in self.agents:

            inf = info_tmp[aid]
            if np.isnan(inf["grid_price"]):
                print(f"⚠️ NaN in price for {aid} at step {self.t}")
            offer = float(inf.get("offer_MW", 0.0))
            demand = float(inf.get("demand_MW", 0.0))
            ask = inf.get("ask_price", None)
            need = inf.get("need_price", None)

            if offer >= 1e-6 and ask is not None:
                sellers.append((float(ask), aid, offer))
            if demand >= 1e-6:
                buyers.append((float(need), aid, demand))

        # 2) 撮合（从最低报价卖家开始）
        sellers.sort(key=lambda x: x[0])  # 价格升序
        # sellers_offersum = sum(sellers[:][2])
        buyers.sort(key=lambda x: x[0], reverse=True)
        # buyers_demandsum = sum(buyers[:][2])
        seller_left = {aid: offer for _, aid, offer in sellers}

        for (need_price, buyer_aid, need) in buyers:
            remaining = need
            for (ask, seller_aid, _) in sellers:
                if remaining <= 1e-9:
                    break
                cap = seller_left.get(seller_aid, 0.0)
                if cap <= 1e-9:
                    continue
                trade = min(remaining, cap)
                check = (ask + need_price) / 2
                # 成交记录（MWh与现金）
                tmp[buyer_aid]["buy_MWh"] += trade * dt_h
                tmp[buyer_aid]["cash_trade"] += check * trade * dt_h  # 买家支出（正）
                tmp[seller_aid]["sell_MWh"] += trade * dt_h
                tmp[seller_aid]["cash_trade"] += check * trade * dt_h  # 卖家收入（正）

                # 更新余量/需求
                seller_left[seller_aid] = cap - trade
                remaining -= trade
            # 剩余由外网补足（见下节统一结算）

        # 3) 统一结算 & 奖励
        rews, infos = {}, {}
        for aid in self.agents:
            inf = info_tmp[aid]
            net_power = float(inf["net_power_MW"])
            net_heat = float(inf["net_heat"])
            local_cost = float(inf["local_cost"])
            p_grid_buy = float(inf.get("outside_price", inf.get("grid_price", 0.0)))

            # 内部成交统计
            market_buy_MWh = tmp[aid]["buy_MWh"]
            market_sell_MWh = tmp[aid]["sell_MWh"]
            market_cash = tmp[aid]["cash_trade"]  # 卖家为收入（正），买家为支出（正）

            # 外网补足（只有买家有）
            demand_MW = float(inf.get("demand_MW", max(0.0, net_power)))
            trade_buy_MW = market_buy_MWh / max(1e-9, dt_h)
            grid_buy_MW = max(0.0, demand_MW - trade_buy_MW)
            grid_cost = p_grid_buy * grid_buy_MW * dt_h

            # 卖不掉的富余电报废
            offer_MW = float(inf.get("offer_MW", max(0.0, -net_power)))
            trade_sell_MW = market_sell_MWh / max(1e-9, dt_h)
            surplus_MW = max(0.0, offer_MW - trade_sell_MW)
            # 废电惩罚
            # 费用口径：支出为正、收入为负
            # - 买家：elec_cost = grid_cost + market_cash（支出）
            # - 卖家：elec_cost = - market_cash（收入记负）
            #   统一写成：
            elec_cost = grid_cost - (market_cash if market_sell_MWh > 0 else 0.0) \
                        + (market_cash if market_buy_MWh > 0 else 0.0)
            # 外网补足热力
            heat_cost = max(0.0, net_heat) * 360
            total_cost = local_cost + elec_cost + heat_cost
            # 单独保留经济成本，处罚仅影响训练奖励，避免混入运行成本统计。
            battery_invalid_action_cost = float(inf.get("battery_invalid_action_cost", 0.0))
            hydrogen_invalid_action_cost = float(inf.get("hydrogen_invalid_action_cost", 0.0))
            # 仅在完整回合末估计剩余储能可回收的电量价值；各储能均以初始容量为基线，
            # 避免把初始能量重复计成收益。残值只进入奖励，不篡改实际运行成本。
            terminal_storage_value = 0.0
            if self.t == self.T - 1:
                storage_env = self.envs[aid]
                if storage_env.storage_type == "battery" and storage_env.es_enabled:
                    recoverable_MWh = max(0.0, storage_env._soc - storage_env.soc_init) * storage_env.E * storage_env.eta_dis
                elif storage_env.storage_type == "hydrogen":
                    recoverable_MWh = max(0.0, storage_env._hsoc - storage_env.h2_soc_init) * storage_env.E_h2 * storage_env.eta_fc_e
                else:
                    recoverable_MWh = 0.0
                terminal_storage_value = recoverable_MWh * storage_env.terminal_electricity_value
            rew = -(total_cost + battery_invalid_action_cost + hydrogen_invalid_action_cost
                    - terminal_storage_value) / 1000.0

            rews[aid] = float(rew)
            ii = dict(inf)
            ii.update({
                "elec_cost": elec_cost,
                "p_grid_buy": grid_cost,
                "h_grid_buy": max(0.0, net_heat),
                "market_buy_MWh": market_buy_MWh,
                "market_sell_MWh": market_sell_MWh,
                "market_cashflow": market_cash if market_sell_MWh > 0 else -market_cash,  # 卖家为 +收入；买家为 +支出
                "grid_buy_MWh": grid_buy_MW * dt_h,
                "surplus_dump_MWh": surplus_MW * dt_h,
                "total_cost": total_cost,
                "terminal_storage_value": terminal_storage_value,
            })
            infos[aid] = ii

        # 推进协调器时钟
        self.t += 1
        # 生成下一个观测（基于 t+1 的外生量）
        obs = {}
        if self.t < self.T:
            self._inject_exogenous_to_all(self.t)
            for aid, env in self.envs.items():
                market_buy = float(infos[aid]["market_buy_MWh"])
                market_sell = float(infos[aid]["market_sell_MWh"])
                market_cash = float(infos[aid]["market_cashflow"])

                avg_price = 0.0
                if market_buy > 1e-6:
                    avg_price = -market_cash / max(1e-6, market_buy)
                elif market_sell > 1e-6:
                    avg_price = +market_cash / max(1e-6, market_sell)

                obs[aid] = env._make_obs(avg_price)

        else:
            obs = obs_tmp  # 已经到末尾，随便给占位即可

        return obs, rews, term_tmp, trunc_tmp, infos
