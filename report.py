"""노트북용 표·그래프. 모든 그래프에 '가정값 사용' 표기."""
import math
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import physics as ph
from config import assumption_note, fall_distance, load_config, material_density, stamp
from data_parser import summary
from fluids import config_fluid, make_fluid
from geometry import make_body
from ml_model import _ctx

MARK = dict(zip(["sphere", "cube", "cylinder", "square_pyramid", "cone", "hemisphere", "octahedron"], "osD^vPX"))


def body_of(cfg, material, shape):
    return make_body(shape, material_density(cfg, material), mass=cfg["experiment"]["sample_mass_g"] * 1e-3,
                     **{k: v for k, v in cfg["shapes"][shape].items() if k != "ko"})


def mean_std_table(tidy, cfg):
    s = summary(tidy)
    s["shape"] = s["shape"].map({k: v["ko"] for k, v in cfg["shapes"].items()})
    s["평균±표준편차[s]"] = [f"{m:.2f} ± {sd:.2f}" if n > 1 else f"{m:.2f}" for m, sd, n in zip(s["mean"], s["std"], s["n"])]
    return s.rename(columns={"material": "재질", "shape": "형상", "fluid": "유체"})[["재질", "형상", "유체", "n", "평균±표준편차[s]"]]


def theory_vs_exp(tidy, cfg):
    ctx, rows = _ctx(cfg), []
    for r in summary(tidy).itertuples():
        b, fl = body_of(cfg, r.material, r.shape), config_fluid(cfg, r.fluid)
        t = ph.transit_time(b, fl, ctx["L"], ctx["h0"], ctx["D"], ctx["wall_model"], 1.0, ctx["added_mass"])
        rows.append(dict(material=r.material, shape=r.shape, fluid=r.fluid, t_exp=r.mean, t_std=r.std, t_theory=t,
                         ratio=r.mean / t))
    return pd.DataFrame(rows)


def plot_theory_vs_exp(df, cfg):
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for (fl, mat), g in df.groupby(["fluid", "material"]):
        ax.errorbar(g.t_theory, g.t_exp, yerr=g.t_std.fillna(0), fmt="o" if mat == "clay" else "s", alpha=.8,
                    mfc="none" if fl == "DW" else None, label=f"{mat}/{fl}")
    lim = [0.5 * min(df.t_theory.min(), df.t_exp.min()), 1.5 * max(df.t_theory.max(), df.t_exp.max())]
    ax.plot(lim, lim, "k--", lw=1, label="y=x")
    ax.set(xscale="log", yscale="log", xlabel="이론 낙하시간 [s]", ylabel="실험 낙하시간 [s]", title="이론 vs 실험")
    ax.legend(fontsize=8)
    return stamp(fig, cfg)


def cd_re_points(tidy, cfg, model=None):
    """실험(평균속도 L/t 기준) Cd-Re 점과, 같은 정의로 환산한 물리/보정모델 점."""
    ctx, rows = _ctx(cfg), []
    for r in summary(tidy).itertuples():
        b, fl = body_of(cfg, r.material, r.shape), config_fluid(cfg, r.fluid)
        w = (b.mass - fl.rho * b.volume) * ph.G
        conv = lambda t: (lambda u: (fl.rho * u * b.d_v / fl.mu, w / (0.5 * fl.rho * u * u * math.pi * b.d_v ** 2 / 4)))(ctx["L"] / t)
        t_ph = ph.transit_time(b, fl, ctx["L"], ctx["h0"], ctx["D"], ctx["wall_model"], 1.0, ctx["added_mass"])
        rows.append(dict(shape=r.shape, psi=b.psi, kind="실험", **dict(zip(("Re", "Cd"), conv(r.mean)))))
        rows.append(dict(shape=r.shape, psi=b.psi, kind="물리", **dict(zip(("Re", "Cd"), conv(t_ph)))))
        if model is not None and model.gp is not None:
            rows.append(dict(shape=r.shape, psi=b.psi, kind="물리+ML", **dict(zip(("Re", "Cd"), conv(model.predict(b, fl)["t"])))))
    return pd.DataFrame(rows)


def plot_cd_re(pts, cfg):
    fig, ax = plt.subplots(figsize=(7, 5))
    Re = np.logspace(2, 5, 100)
    ax.plot(Re, [ph.cd_clift_gauvin(x) for x in Re], "k-", lw=1.5, label="구 (Clift-Gauvin)")
    for psi, ls in ((0.846, "--"), (0.675, ":")):
        ax.plot(Re, [ph.cd_haider_levenspiel(x, psi) for x in Re], "gray", ls=ls, lw=1, label=f"Haider-Levenspiel ψ={psi}")
    for kind, fc in (("실험", "C3"), ("물리", "C0"), ("물리+ML", "C2")):
        g = pts[pts.kind == kind]
        for shp, gg in g.groupby("shape"):
            ax.scatter(gg.Re, gg.Cd, marker=MARK.get(shp, "o"), c=fc, s=30, alpha=.8,
                       label=kind if shp == g["shape"].iloc[0] else None)
    ax.set(xscale="log", yscale="log", xlabel="Re (d_v, 평균속도 L/t)", ylabel="Cd", title="Cd-Re (마커=형상, 색=출처)")
    ax.legend(fontsize=7)
    return stamp(fig, cfg)


def scenario_table(cfg, model=None, material="clay", wt=(0, 10, 30, 50, 70), T=None):
    """글리세린 농도별·형상별 종말속도[cm/s]와 낙하시간."""
    T = T or cfg["experiment"]["temperature_C"]
    ctx, rows = _ctx(cfg), []
    for w_ in wt:
        fl = make_fluid(f"gly{w_}", {"kind": "glycerin_water", "wt_pct": w_}, T)
        for shp, spec in cfg["shapes"].items():
            b = body_of(cfg, material, shp)
            if b.density <= fl.rho:
                continue
            corr = model.predict(b, fl)["corr"] if model is not None and model.gp is not None else 1.0
            ut, Re, cd = ph.terminal_velocity(b, fl, ctx["D"], ctx["wall_model"], corr)
            t = ph.transit_time(b, fl, ctx["L"], ctx["h0"], ctx["D"], ctx["wall_model"], corr, ctx["added_mass"])
            rows.append(dict(wt=w_, shape=spec["ko"], u_t_cm_s=ut * 100, Re=Re, t=t))
    return pd.DataFrame(rows)


def plot_scenario(df, cfg, material="clay"):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for shp, g in df.groupby("shape", sort=False):
        ax[0].plot(g.wt, g.u_t_cm_s, "o-", label=shp)
    ax[0].set(yscale="log", xlabel="글리세린 농도 [wt%]", ylabel="종말속도 [cm/s]", title=f"{material}, 질량 {cfg['experiment']['sample_mass_g']:g} g")
    ax[0].legend(fontsize=7)
    pv = df.pivot(index="shape", columns="wt", values="u_t_cm_s")
    rank = pv.rank(ascending=False).astype(int)
    im = ax[1].imshow(rank.values, cmap="viridis_r", aspect="auto")
    ax[1].set_xticks(range(len(rank.columns)), [f"{c}%" for c in rank.columns])
    ax[1].set_yticks(range(len(rank)), rank.index)
    for i in range(rank.shape[0]):
        for j in range(rank.shape[1]):
            ax[1].text(j, i, rank.values[i, j], ha="center", va="center", color="w")
    ax[1].set_title("침강속도 순위 (1=가장 빠름)")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return stamp(fig, cfg)


def plot_separation(cfg, model=None):
    """분급 논의용: 구 대비 다른 형상의 침강속도비. 1에서 멀수록 분리 쉬움."""
    df = scenario_table(cfg, model, wt=range(0, 71, 10))
    pv = df.pivot(index="wt", columns="shape", values="u_t_cm_s")
    ratio = pv.div(pv["구"], axis=0).drop(columns="구")
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ratio.plot(ax=ax, marker="o")
    ax.axhline(1, c="k", lw=.8)
    ax.set(xlabel="글리세린 농도 [wt%]", ylabel="u_t(형상) / u_t(구)", title="형상에 따른 침강속도 분리도 (같은 질량·재질)")
    return stamp(fig, cfg)
