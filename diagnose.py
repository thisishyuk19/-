"""클레이 구 + DW: 이론 낙하시간 vs 실측(약 2.6 s). 어느 가정(벽효과/낙하거리/가속구간)이 맞는지 점검.
실행: python diagnose.py"""
import numpy as np
import pandas as pd
from scipy.optimize import brentq

import physics as ph
from config import OUT, assumption_note, fall_distance, load_config, material_density
from fluids import config_fluid
from geometry import make_body

TOL = 0.15      # 실측과 15 % 이내면 '일치'


def run(cfg=None, verbose=True):
    cfg = cfg or load_config()
    e, ref = cfg["experiment"], cfg["reference_measurement"]
    L, D0, h0 = e["fall_distance_m"], e["column_inner_diameter_cm"] / 100, e["release_above_start_m"]
    wm, am = cfg["physics"]["wall_model"], cfg["physics"]["added_mass_coefficient"]
    body = make_body(ref["shape"], material_density(cfg, ref["material"]), mass=e["sample_mass_g"] * 1e-3)
    fl, t_meas = config_fluid(cfg, ref["fluid"]), ref["time_s"]

    T = lambda **k: ph.transit_time(body, fl, **{"L": L, "h0": h0, "D": D0, "wall_model": wm, "added_mass": am, **k})
    rows = []

    def add(group, label, t, plausible=True):
        err = (t - t_meas) / t_meas
        rows.append({"가정": group, "조건": label, "예측시간[s]": t, "오차[%]": 100 * err,
                     "일치": abs(err) < TOL, "상식적범위": plausible})

    ut, Re, cd = ph.terminal_velocity(body, fl, D0, wm)
    add("기준", f"D={D0*100:g} cm, L={L:g} m, 정지출발", T())
    add("기준", "단순식 t=L/u_t", L / ut)
    for D in (None, 0.30, 0.20, 0.14, 0.12, 0.10, 0.08, 0.06, 0.04):                # (a) 벽효과
        add("(a) 칼럼내경", "벽 없음" if D is None else f"D={D*100:g} cm", T(D=D), D is None or 0.08 <= D <= 0.12)
    for Le in (1.0, 0.8, 0.6, 0.5, 0.4, 0.3):                                       # (b) 유효 낙하거리
        add("(b) 유효낙하거리", f"L={Le:g} m", T(L=Le), Le >= 0.5)
    for h in (0.0, 0.05, 0.1, 0.2, 0.5):                                            # (c) 가속구간
        add("(c) 가속구간", f"시작센서 위 {h*100:g} cm에서 출발", T(h0=h))
    for rho in (1.5, 1.9, 2.81):                                                    # (d) 시료 밀도(질량 23 g 고정)
        b2 = make_body(ref["shape"], rho * 1000, mass=e["sample_mass_g"] * 1e-3)
        add("(d) 시료밀도", f"밀도 {rho:g} g/cm3 (d_v={b2.d_v*1e3:.1f} mm)",
            ph.transit_time(b2, fl, L, h0, D0, wm, added_mass=am), rho != 1.5)
    df = pd.DataFrame(rows)

    # 실측과 정확히 맞추려면 각 인자가 얼마여야 하는가
    need = {}
    try:
        need["L_eff[m]"] = brentq(lambda x: T(L=x) - t_meas, 0.05, 20.0)
    except ValueError:
        need["L_eff[m]"] = np.nan
    try:
        need["D[cm]"] = 100 * brentq(lambda x: T(D=x) - t_meas, body.d_v * 1.05, 1.0)
    except ValueError:
        need["D[cm]"] = np.nan
    try:
        need["Cd 배수"] = brentq(lambda c: T(corr=c) - t_meas, 0.5, 500)
    except ValueError:
        need["Cd 배수"] = np.nan
    try:
        need["밀도[g/cm3]"] = brentq(lambda r: ph.transit_time(make_body(ref["shape"], r * 1000, mass=e["sample_mass_g"] * 1e-3),
                                                         fl, L, h0, D0, wm, added_mass=am) - t_meas, 1.01, 2.81)
    except ValueError:
        need["밀도[g/cm3]"] = np.nan
    need["이론 u_t[m/s]"], need["실측 평균속도 L/t[m/s]"] = ut, L / t_meas
    need["Re(이론)"], need["Cd(이론,벽효과 포함)"] = Re, cd

    ok = df[df["일치"] & df["상식적범위"] & (df["가정"] != "기준")]
    groups = sorted(set(ok["가정"]))
    if groups:
        verdict = f"실측과 일치하는 가정: {', '.join(groups)} -> 해당 보정 항을 config 에 반영."
    else:
        verdict = ("상식적 범위의 어떤 가정(벽효과·낙하거리·가속구간)으로도 실측을 재현하지 못함. "
                   f"실측 평균속도 {L/t_meas:.2f} m/s 는 이론 u_t {ut:.2f} m/s 의 {L/t_meas/ut*100:.0f} %. "
                   f"질량 23 g 고정 시 실측과 맞는 구의 밀도는 약 {need['밀도[g/cm3]']:.2f} g/cm3 (가정 2.81). "
                   "측정 정의(스톱워치 시작/정지 지점, 센서 위치), 시료 실제 밀도·크기, 유체, 낙하 중 회전·표류를 먼저 확인할 것. "
                   f"모델에 반영한다면 Cd 보정배수 약 {need['Cd 배수']:.1f}배 또는 유효거리 L_eff≈{need['L_eff[m]']:.1f} m(실제 1 m 보다 김 -> 비현실적) 가 필요.")
    if verbose:
        print(f"[{assumption_note(cfg)}]")
        print(f"시료: {ref['material']} {ref['shape']}  d_v={body.d_v*1e3:.1f} mm, 유체 {fl.name} rho={fl.rho:.0f} mu={fl.mu*1e3:.2f} cP")
        print(f"실측(기준값) {t_meas} s\n")
        print(df.round(3).to_string(index=False))
        print("\n필요 조건:", {k: round(float(v), 3) for k, v in need.items()})
        print("\n결론:", verdict)
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / "diagnose.csv", index=False, encoding="utf-8-sig")
    return df, need, verdict


if __name__ == "__main__":
    run()
