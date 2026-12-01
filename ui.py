"""Colab ipywidgets UI. 형상·치수·밀도·질량·유체·농도·온도 -> u_t, Re, Cd, 낙하시간, u(t), 형상 비교."""
import matplotlib.pyplot as plt
import numpy as np

import physics as ph
from config import assumption_note, load_config, material_density, setup_korean_font
from fluids import SIMPLE_FLUIDS, make_fluid, simple_fluid
from geometry import make_body


setup_korean_font()


def get_fluid(kind, T, wt_pct=30.0):
    """kind: 'DW' | 'glycerin' | SIMPLE_FLUIDS 키."""
    if kind == "DW":
        return make_fluid("DW", {"kind": "water"}, T)
    if kind == "glycerin":
        return make_fluid("글리세린 수용액", {"kind": "glycerin_water", "wt_pct": wt_pct}, T)
    return simple_fluid(kind)


def simulate(shape, density_g_cm3, fluid, mass_g=None, volume_cm3=None, D_cm=10.0, L_cm=100.0, h0_cm=0.0,
             cfg=None, model=None, **shape_opts):
    """한 조건 계산. model(HybridModel)이 있으면 ML 보정 적용. 값은 cm·g 입력."""
    cfg = cfg or load_config()
    body = make_body(shape, density_g_cm3 * 1000,
                     mass=mass_g * 1e-3 if mass_g else None, volume=volume_cm3 * 1e-6 if volume_cm3 else None,
                     **shape_opts)
    D, L, h0 = D_cm / 100, L_cm / 100, h0_cm / 100
    wm, am = cfg["physics"]["wall_model"], cfg["physics"]["added_mass_coefficient"]
    if body.density <= fluid.rho:
        return dict(body=body, fluid=fluid, floats=True)
    corr, lo, hi = 1.0, None, None
    if model is not None and model.gp is not None:
        p = model.predict(body, fluid, D, L, h0)
        corr, lo, hi = p["corr"], p["t_lo"], p["t_hi"]
    ut, Re, cd = ph.terminal_velocity(body, fluid, D, wm, corr)
    t = ph.transit_time(body, fluid, L, h0, D, wm, corr, am)
    tmax = max(2.5 * t, 1.0)
    tt, x, u = ph.fall_curve(body, fluid, tmax, D, wm, corr, am)
    return dict(body=body, fluid=fluid, floats=False, u_t=ut, Re=Re, Cd=cd, t=t, t_lo=lo, t_hi=hi,
                corr=corr, curve=(tt, u), D=D, L=L)


def compare_shapes(density_g_cm3, fluid, mass_g, D_cm=10.0, L_cm=100.0, cfg=None, model=None):
    cfg = cfg or load_config()
    res = {}
    for k, spec in cfg["shapes"].items():
        r = simulate(k, density_g_cm3, fluid, mass_g=mass_g, D_cm=D_cm, L_cm=L_cm, cfg=cfg, model=model,
                     **{a: v for a, v in spec.items() if a != "ko"})
        res[spec["ko"]] = r
    return res


def plot(r, comp, cfg):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    if not r["floats"]:
        t, u = r["curve"]
        ax[0].plot(t, u * 100)
        ax[0].axhline(r["u_t"] * 100, ls="--", c="gray", label=f"u_t={r['u_t']*100:.1f} cm/s")
        ax[0].axvline(r["t"], ls=":", c="C3", label=f"{r['L']*100:g} cm 통과 {r['t']:.2f} s")
        ax[0].set(xlabel="t [s]", ylabel="u [cm/s]", title="u(t)")
        ax[0].legend()
    names = [k for k, v in comp.items() if not v["floats"]]
    ax[1].barh(names, [comp[k]["t"] for k in names], color="C0")
    ax[1].set(xlabel="낙하시간 [s]", title="형상 비교 (같은 질량·재질·유체)")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.text(0.01, 0.005, assumption_note(cfg), fontsize=7, color="gray")
    return fig


def launch(model=None, cfg=None):
    import ipywidgets as w
    from IPython.display import display
    cfg = cfg or load_config()
    W = lambda cls, **k: cls(style={"description_width": "90px"}, **k)
    shape = W(w.Dropdown, description="형상", options=[(v["ko"], k) for k, v in cfg["shapes"].items()] + [("타원체", "ellipsoid")])
    mat = W(w.Dropdown, description="재질", options=list(cfg["materials"]) + ["직접입력"])
    rho = W(w.FloatText, description="밀도 g/cm3", value=cfg["materials"]["clay"]["density"])
    mode = W(w.ToggleButtons, description="고정", options=[("질량", "mass"), ("부피", "volume")])
    mass = W(w.FloatText, description="질량 g / 부피 cm3", value=cfg["experiment"]["sample_mass_g"])
    fl = W(w.Dropdown, description="유체", options=[("증류수", "DW"), ("글리세린 수용액", "glycerin")] + [(k, k) for k in SIMPLE_FLUIDS])
    wt = W(w.FloatSlider, description="글리세린 wt%", value=30, min=0, max=90, step=1)
    T = W(w.FloatSlider, description="온도 °C", value=cfg["experiment"]["temperature_C"], min=5, max=60, step=1)
    D = W(w.FloatText, description="칼럼 내경 cm", value=cfg["experiment"]["column_inner_diameter_cm"])
    L = W(w.FloatText, description="낙하거리 cm", value=cfg["experiment"]["fall_distance_m"] * 100)
    ml = w.Checkbox(description="ML 보정 사용", value=model is not None and model.gp is not None, disabled=model is None)
    out = w.Output()

    def sync(_=None):
        if mat.value != "직접입력":
            rho.value = cfg["materials"][mat.value]["density"]
    mat.observe(sync, "value")

    def run(_=None):
        with out:
            out.clear_output(wait=True)
            fluid = get_fluid(fl.value, T.value, wt.value)
            kw = {"mass_g": mass.value} if mode.value == "mass" else {"volume_cm3": mass.value}
            mg = mass.value if mode.value == "mass" else mass.value * rho.value
            m = model if ml.value else None
            opts = {a: v for a, v in cfg["shapes"].get(shape.value, {}).items() if a != "ko"}
            r = simulate(shape.value, rho.value, fluid, D_cm=D.value, L_cm=L.value, cfg=cfg, model=m, **kw, **opts)
            comp = compare_shapes(rho.value, fluid, mg, D.value, L.value, cfg, m)
            b = r["body"]
            print(f"유체: {fluid.name}  rho={fluid.rho/1000:.4f} g/cm3, mu={fluid.mu*1e3:.3f} cP ({fluid.note})")
            print(f"치수[mm]: {b.dims_mm}  부피 {b.volume*1e6:.2f} cm3  질량 {b.mass*1e3:.2f} g  d_v={b.d_v*1e3:.1f} mm  "
                  f"구형도 {b.psi:.3f}  종횡비 {b.aspect:.2f}")
            if r["floats"]:
                print("재료 밀도가 유체보다 작아 침강하지 않습니다(뜸).")
            else:
                rng = f"  (95% 구간 {r['t_lo']:.2f}~{r['t_hi']:.2f} s)" if r["t_lo"] else ""
                print(f"u_t={r['u_t']*100:.2f} cm/s  Re={r['Re']:.0f}  Cd={r['Cd']:.3f}  낙하시간={r['t']:.2f} s{rng}  보정배수={r['corr']:.2f}")
            print(assumption_note(cfg))
            plt.show(plot(r, comp, cfg))
    btn = w.Button(description="계산", button_style="primary")
    btn.on_click(run)
    display(w.VBox([w.HBox([w.VBox([shape, mat, rho, mode, mass]), w.VBox([fl, wt, T, D, L, ml])]), btn, out]))
    run()
