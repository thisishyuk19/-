"""physics 위의 잔차 학습: log(Cd 보정계수) = f(Re, 구형도, 종횡비, 투영면적비, 밀도비, d/D).
GP(scikit-learn)는 데이터가 적을 때 안정적이고 예측 불확실성을 준다. 사전평균 0 -> 데이터에서 멀면 물리모델로 회귀."""
import math
import warnings
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel as C, RBF, WhiteKernel

import physics as ph
from config import fall_distance, load_config, material_density
from fluids import config_fluid
from geometry import make_body

FEATURES = ["log10_Re", "psi", "aspect", "a_proj", "rho_ratio", "d_over_D"]


def _ctx(cfg):
    e = cfg["experiment"]
    return dict(L=fall_distance(cfg), h0=e["release_above_start_m"], D=e["column_inner_diameter_cm"] / 100,
                wall_model=cfg["physics"]["wall_model"], added_mass=cfg["physics"]["added_mass_coefficient"])


def features(body, fluid, D, wall_model="haberman_munroe"):
    """Re 는 보정 전 물리모델의 종말 Re (처음 보는 형상에도 계산 가능)."""
    _, Re, _ = ph.terminal_velocity(body, fluid, D, wall_model)
    return np.array([math.log10(Re), body.psi, body.aspect, body.a_proj, body.density / fluid.rho,
                     body.d_v / D if D else 0.0])


def implied_log_corr(body, fluid, t_meas, ctx):
    """실측 시간을 정확히 재현하는 Cd 보정배수의 log. 범위 밖이면 nan."""
    f = lambda x: ph.transit_time(body, fluid, ctx["L"], ctx["h0"], ctx["D"], ctx["wall_model"],
                                  corr=math.exp(x), added_mass=ctx["added_mass"]) - t_meas
    lo, hi = -2.5, 4.0
    return brentq(f, lo, hi, xtol=1e-4) if f(lo) < 0 < f(hi) else float("nan")


def build_training(tidy, cfg):
    """tidy(또는 요약) -> 조건별 [특징, y=log 보정배수]. 조건 = (재질, 형상, 유체)."""
    ctx, rows, bodies = _ctx(cfg), [], {}
    mean = tidy.groupby(["material", "shape", "fluid"], sort=False).time_s.mean().dropna().reset_index()
    for r in mean.itertuples():
        if (r.material, r.shape) not in bodies:
            bodies[r.material, r.shape] = make_body(
                r.shape, material_density(cfg, r.material), mass=cfg["experiment"]["sample_mass_g"] * 1e-3,
                **{k: v for k, v in cfg["shapes"][r.shape].items() if k != "ko"})
        b, fl = bodies[r.material, r.shape], config_fluid(cfg, r.fluid)
        y = implied_log_corr(b, fl, r.time_s, ctx)
        if math.isnan(y):
            continue
        rows.append(dict(material=r.material, shape=r.shape, fluid=r.fluid, t_meas=r.time_s, y=y,
                         **dict(zip(FEATURES, features(b, fl, ctx["D"], ctx["wall_model"])))))
    return pd.DataFrame(rows)


class ResidualGP:
    def fit(self, train):
        X = train[FEATURES].to_numpy(float)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        k = C(1.0, (1e-2, 1e2)) * RBF(np.ones(len(FEATURES)) * 3, (0.5, 50)) + WhiteKernel(0.02, (1e-4, 1.0))
        self.gp = GaussianProcessRegressor(k, n_restarts_optimizer=5, random_state=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            self.gp.fit((X - self.mu) / self.sd, train["y"].to_numpy(float))
        return self

    def predict(self, x):
        m, s = self.gp.predict(((np.atleast_2d(x) - self.mu) / self.sd), return_std=True)
        return m, s


class HybridModel:
    """물리(ODE) x exp(GP 보정). 학습 데이터가 없으면 순수 물리모델."""

    def __init__(self, cfg=None):
        self.cfg = cfg or load_config()
        self.ctx = _ctx(self.cfg)
        self.gp = None

    def fit(self, tidy):
        self.train = build_training(tidy, self.cfg)
        self.gp = ResidualGP().fit(self.train) if len(self.train) >= 3 else None
        return self

    def predict(self, body, fluid, D=None, L=None, h0=None):
        c = dict(self.ctx, **{k: v for k, v in dict(D=D, L=L, h0=h0).items() if v is not None})
        if self.gp is None:
            m, s = 0.0, 0.0
        else:
            m, s = self.gp.predict(features(body, fluid, c["D"], c["wall_model"]))
            m, s = float(m[0]), float(s[0])
        T = lambda corr: ph.transit_time(body, fluid, c["L"], c["h0"], c["D"], c["wall_model"], corr, c["added_mass"])
        ut, Re, cd = ph.terminal_velocity(body, fluid, c["D"], c["wall_model"], math.exp(m))
        return dict(corr=math.exp(m), log_corr_sd=s, u_t=ut, Re=Re, Cd=cd, t=T(math.exp(m)),
                    t_lo=T(math.exp(m - 2 * s)), t_hi=T(math.exp(m + 2 * s)), t_physics=T(1.0))


def loso(tidy, cfg=None):
    """leave-one-shape-out: 형상 하나를 통째로 빼고 학습 -> 처음 보는 형상의 시간을 예측."""
    cfg = cfg or load_config()
    ctx = _ctx(cfg)
    full = build_training(tidy, cfg)
    out = []
    for shp in full["shape"].unique():
        tr, te = full[full["shape"] != shp], full[full["shape"] == shp]
        gp = ResidualGP().fit(tr) if len(tr) >= 3 else None
        for r in te.itertuples():
            b = make_body(r.shape, material_density(cfg, r.material), mass=cfg["experiment"]["sample_mass_g"] * 1e-3,
                          **{k: v for k, v in cfg["shapes"][r.shape].items() if k != "ko"})
            fl = config_fluid(cfg, r.fluid)
            m, s = (gp.predict(features(b, fl, ctx["D"], ctx["wall_model"])) if gp else ([0.0], [0.0]))
            T = lambda corr: ph.transit_time(b, fl, ctx["L"], ctx["h0"], ctx["D"], ctx["wall_model"], corr, ctx["added_mass"])
            t_phys, t_hyb = T(1.0), T(math.exp(m[0]))
            out.append(dict(shape=r.shape, material=r.material, fluid=r.fluid, t_meas=r.t_meas, t_physics=t_phys,
                            t_hybrid=t_hyb, sd_log_corr=float(s[0]),
                            err_physics_pct=100 * (t_phys / r.t_meas - 1), err_hybrid_pct=100 * (t_hyb / r.t_meas - 1)))
    return pd.DataFrame(out)


def loso_summary(df):
    g = df.assign(a=df.err_physics_pct.abs(), b=df.err_hybrid_pct.abs()).groupby("shape")[["a", "b"]].mean()
    g.columns = ["물리모델 MAPE[%]", "물리+ML MAPE[%]"]
    g.loc["전체"] = g.mean()
    return g.round(1)
