"""유체 물성. 물/글리세린-물은 온도·농도 상관식, 그 외는 20 °C 대표값 사전."""
from dataclasses import dataclass
import math


@dataclass
class Fluid:
    name: str
    rho: float          # kg/m3
    mu: float           # Pa·s
    note: str = ""


def water_density(T):
    """Tanaka 등(2001) 순수 물 밀도, T [°C] -> kg/m3."""
    return 999.97495 * (1 - (T - 3.983035) ** 2 * (T + 301.797) / (522528.9 * (T + 69.34881)))


def glycerol_density(T):
    return 1273.3 - 0.6121 * T


def glycerin_water(wt_pct, T):
    """글리세린 수용액 (rho kg/m3, mu Pa·s).
    점도: Cheng (2008) Ind. Eng. Chem. Res. 47, 3285. 밀도: 이상혼합 + 수축 보정(CRC 표와 대조, ~0.2 %)."""
    cm = wt_pct / 100.0
    rw, rg = water_density(T), glycerol_density(T)
    rho = 1.0 / (cm / rg + (1 - cm) / rw) * (1 + 0.0385 * cm * (1 - cm))
    mw = 1.790 * math.exp((-1230 - T) * T / (36100 + 360 * T))            # mPa·s
    mg = 12100 * math.exp((-1233 + T) * T / (9900 + 70 * T))
    a = 0.705 - 0.0017 * T
    b = (4.9 + 0.036 * T) * a ** 2.5
    alpha = 1 - cm + a * b * cm * (1 - cm) / (a * cm + b * (1 - cm))
    mu = mw ** alpha * mg ** (1 - alpha) * 1e-3
    return rho, mu


# 20 °C 근방 대표값(참고용; 정확한 값은 직접 입력). rho g/cm3, mu cP
SIMPLE_FLUIDS = {
    "water": (0.998, 1.0), "ethanol": (0.789, 1.2), "seawater": (1.025, 1.08),
    "olive_oil": (0.91, 84.0), "mineral_oil": (0.85, 30.0), "castor_oil": (0.96, 986.0),
    "glycerol_100": (1.261, 1410.0),
}


def simple_fluid(name):
    rho, mu = SIMPLE_FLUIDS[name]
    return Fluid(name, rho * 1000, mu * 1e-3, "20 °C 대표값(가정)")


def custom_fluid(name, rho_g_cm3, mu_cP):
    return Fluid(name, rho_g_cm3 * 1000, mu_cP * 1e-3, "직접 입력")


def make_fluid(name, spec, T):
    """config.yaml 의 fluids 항목 -> Fluid. rho/mu 값이 있으면 상관식을 덮어쓴다."""
    kind = spec.get("kind", "custom")
    if kind == "water":
        rho, mu = water_density(T), glycerin_water(0, T)[1]
    elif kind == "glycerin_water":
        rho, mu = glycerin_water(spec["wt_pct"], T)
    else:
        rho, mu = None, None
    over = [spec.get("rho_g_cm3"), spec.get("mu_cP")]
    note = "상관식" if rho else "입력값"
    if over[0] is not None:
        rho, note = over[0] * 1000, "rho 덮어쓰기"
    if over[1] is not None:
        mu = over[1] * 1e-3
    label = f"{name}" + (f" {spec['wt_pct']:g} wt%" if kind == "glycerin_water" else "")
    return Fluid(label, rho, mu, f"{note}, T={T:g} °C")


def config_fluid(cfg, name):
    return make_fluid(name, cfg["fluids"][name], cfg["experiment"]["temperature_C"])
