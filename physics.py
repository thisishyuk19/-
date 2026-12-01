"""중력-부력-항력(+added mass) ODE. 낙하거리-시간 곡선에서 센서 구간 통과시간을 구한다 (t = L/u_t 아님)."""
import math
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

G = 9.80665


# ---------- 항력계수 ----------
def cd_schiller_naumann(Re):
    """Re < ~1000 에서 유효(이후 0.44 고정)."""
    return 24 / Re * (1 + 0.15 * Re ** 0.687) if Re < 1000 else 0.44


def cd_clift_gauvin(Re):
    """구, Re < 3e5."""
    return 24 / Re * (1 + 0.15 * Re ** 0.687) + 0.42 / (1 + 42500 * Re ** -1.16)


def cd_haider_levenspiel(Re, psi):
    """비구형 입자. Re, Cd 모두 등가구직경 d_v 기준."""
    A = math.exp(2.3288 - 6.4581 * psi + 2.4486 * psi ** 2)
    B = 0.0964 + 0.5565 * psi
    C = math.exp(4.905 - 13.8944 * psi + 18.4222 * psi ** 2 - 10.2599 * psi ** 3)
    D = math.exp(1.4681 + 12.2584 * psi - 20.7322 * psi ** 2 + 15.8855 * psi ** 3)
    return 24 / Re * (1 + A * Re ** B) + C / (1 + D / Re)


def cd_base(Re, psi):
    Re = max(Re, 1e-9)
    return cd_clift_gauvin(Re) if psi > 0.999 else cd_haider_levenspiel(Re, psi)


# ---------- 벽효과 (lam = d/D) ----------
def _f_stokes(lam, model):
    if model == "francis_munroe":                      # Francis (1933), Re<0.2
        return ((1 - lam) / (1 - 0.475 * lam)) ** 4
    k = (1 - 0.75857 * lam ** 5) / (1 - 2.1050 * lam + 2.0865 * lam ** 3 - 1.7068 * lam ** 5 + 0.72603 * lam ** 6)
    return 1 / k                                       # Haberman-Sayre (1958)


def wall_factor(lam, Re, model="haberman_munroe"):
    """u/u_inf (<=1). 저Re: Haberman-Sayre/Francis, 고Re: Munroe 1-lam^1.5, 사이는 Re/(Re+100) 가중(공학적 보간)."""
    if model == "none" or lam <= 0:
        return 1.0
    lam = min(lam, 0.95)
    w = Re / (Re + 100.0)
    return (1 - w) * _f_stokes(lam, model) + w * (1 - lam ** 1.5)


def _drag_multiplier(lam, Re, model):
    """속도비 f 를 항력 증가 K 로 환산: Stokes K=1/f, Newton K=1/f^2."""
    if model == "none" or lam <= 0:
        return 1.0
    w = Re / (Re + 100.0)
    return wall_factor(lam, Re, model) ** -(1 + w)


# ---------- 힘 균형 ----------
def _setup(body, fluid, D, model, corr):
    lam = body.d_v / D if D else 0.0
    A = math.pi * body.d_v ** 2 / 4
    w_eff = (body.mass - fluid.rho * body.volume) * G      # 수중 무게(부력 차감)
    if w_eff <= 0:
        raise ValueError("재료 밀도가 유체보다 작아 침강하지 않음(뜸)")

    def drag(u):                                           # 항력 [N] (u>=0)
        Re = max(fluid.rho * u * body.d_v / fluid.mu, 1e-9)
        c = corr(Re, body, fluid, D) if callable(corr) else corr
        return 0.5 * fluid.rho * A * cd_base(Re, body.psi) * c * _drag_multiplier(lam, Re, model) * u * u
    return w_eff, drag, lam


def terminal_velocity(body, fluid, D=None, wall_model="haberman_munroe", corr=1.0):
    """종말속도 u_t [m/s], Re, Cd(보정·벽효과 포함 겉보기)."""
    w_eff, drag, lam = _setup(body, fluid, D, wall_model, corr)
    u = brentq(lambda u: drag(u) - w_eff, 1e-9, 50.0, xtol=1e-12)
    Re = fluid.rho * u * body.d_v / fluid.mu
    cd = w_eff / (0.5 * fluid.rho * u * u * math.pi * body.d_v ** 2 / 4)
    return u, Re, cd


def fall_curve(body, fluid, t_max, D=None, wall_model="haberman_munroe", corr=1.0, added_mass=0.5, n=400):
    """정지 상태 출발 u(t), x(t)."""
    w_eff, drag, _ = _setup(body, fluid, D, wall_model, corr)
    m_eff = body.mass + added_mass * fluid.rho * body.volume
    f = lambda t, y: [y[1], (w_eff - drag(max(y[1], 0.0))) / m_eff]
    t = np.linspace(0, t_max, n)
    s = solve_ivp(f, (0, t_max), [0.0, 0.0], t_eval=t, method="LSODA", rtol=1e-8, atol=1e-10)
    return s.t, s.y[0], s.y[1]


def transit_time(body, fluid, L=1.0, h0=0.0, D=None, wall_model="haberman_munroe", corr=1.0, added_mass=0.5):
    """시작 센서(출발점에서 h0 아래)부터 L 아래 센서까지의 통과시간 [s]. h0=0이면 정지 상태에서 출발."""
    w_eff, drag, _ = _setup(body, fluid, D, wall_model, corr)
    m_eff = body.mass + added_mass * fluid.rho * body.volume
    f = lambda t, y: [y[1], (w_eff - drag(max(y[1], 0.0))) / m_eff]
    ut = terminal_velocity(body, fluid, D, wall_model, corr)[0]
    t_max = 3 * (h0 + L) / ut + 20 * m_eff * ut / w_eff + 1.0
    ev = [lambda t, y, h=h: y[0] - h for h in (h0, h0 + L)]
    for e in ev:
        e.terminal = False
    ev[1].terminal = True
    s = solve_ivp(f, (0, t_max), [0.0, 0.0], events=ev, method="LSODA", rtol=1e-9, atol=1e-11)
    t2 = s.t_events[1]
    if len(t2) == 0:
        raise RuntimeError("t_max 안에 도달하지 못함")
    t1 = 0.0 if h0 == 0 else s.t_events[0][0]
    return float(t2[0] - t1)
