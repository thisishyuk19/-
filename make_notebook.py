"""notebook.ipynb 생성: python make_notebook.py"""
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
C = []

C.append(md("""# 단일구 침강속도 확장 실험: 임의 형상·물성·유체의 종말속도 예측
화공생물공학실험 6번 추가실험. 7개 형상(구, 정육면체, 원기둥, 사각뿔, 원뿔, 반구, 마름모)을 DW와 글리세린 30 wt% 수용액에서 낙하시킨 시간으로 물리모델을 검증·보정하고 임의 조건으로 확장한다.
**모든 가정값은 `config.yaml` 한 곳**이며, 모든 표·그래프에 *가정값 사용*(칼럼 내경, 온도, 정규 형상)이 표시된다."""))

C.append(md("### 1. 환경: 설치 · 저장소 · GPU 확인"))
C.append(code('''import os, sys
IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    !pip install -q trimesh torch scikit-learn openpyxl ipywidgets pyyaml
    !apt-get -qq install -y fonts-nanum > /dev/null
    if not os.path.exists("config.yaml"):
        !git clone -q https://github.com/thisishyuk19/-.git settling
        %cd settling
sys.path.insert(0, os.getcwd())'''))
C.append(code('''# GPU 확인. 물리 ODE와 GP는 CPU로 충분하다. GPU는 선택 기능(validate_lbm.py, Taichi)에서만 쓴다.
try:
    import torch
    print("torch", torch.__version__, "| CUDA:", torch.cuda.is_available(), "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU만 사용")
except ImportError:
    print("torch 없음 (본 프로젝트의 계산에는 불필요)")'''))

C.append(md("### 2. 설정과 정규 형상 치수표 (질량 23 g 고정, 부피 = 질량/밀도)"))
C.append(code('''import warnings; warnings.filterwarnings("ignore")
import pandas as pd, numpy as np, matplotlib.pyplot as plt
from IPython.display import display
import config, geometry, physics, diagnose, data_parser, ml_model, report, ui
print("한글 폰트:", config.setup_korean_font())
pd.set_option("display.width", 200)
cfg = config.load_config()
print(config.assumption_note(cfg))
display(geometry.dimension_table(cfg))'''))

C.append(md("""### 3. 데이터 로드 → 평균·표준편차(n=3)
`data.xlsx`를 올리면 형상 이름 행을 탐지해 tidy 표로 바꾼다(O~S열 금속구 데이터는 무시, 빈 셀은 NaN).
**파일이 없으면 DEMO 데이터(물리모델로 만든 가짜 값, 실측 아님)로 파이프라인만 시연한다.**"""))
C.append(code('''from pathlib import Path
if IN_COLAB and not Path(cfg["data_file"]).exists():
    from google.colab import files
    up = files.upload()
    if up:
        Path(cfg["data_file"]).write_bytes(next(iter(up.values())))
IS_DEMO = not Path(cfg["data_file"]).exists()
if IS_DEMO:
    import demo_data
    demo_data.write_layout_xlsx("demo.xlsx", demo_data.physics_times(lambda b: 1.0 + 4.0 * (1 - b.psi) + 1.5, noise=0.04))
    DATA = "demo.xlsx"
    print("!!! DEMO 데이터 사용 중: 아래 모든 결과는 실측이 아님 !!!")
else:
    DATA = cfg["data_file"]
tidy = data_parser.parse(DATA, cfg)
print("저장:", data_parser.save_tidy(tidy), "| 측정값", tidy.time_s.count(), "/", len(tidy), "칸")
tidy.head()'''))
C.append(code('''display(report.mean_std_table(tidy, cfg))'''))

C.append(md("### 4. 진단: 이론이 실측(약 2.6 s)과 맞는가?\n클레이 구 + DW. 벽효과·유효 낙하거리·가속구간·시료 밀도를 각각 바꿔 어느 가정이 실측과 맞는지 본다."))
C.append(code('''diag, need, verdict = diagnose.run(cfg)'''))
C.append(md("""**진단 결과 해석 후 할 일:** 위 결론이 "상식적 가정으로 재현 불가"이면 먼저 측정 정의(스톱워치 시작/정지 지점), 시료의 실제 밀도·크기, 유체를 확인한다.
원인을 확인해 `config.yaml`을 고치면(예: `effective_fall_distance_m`) 아래 모든 계산이 따라 바뀐다. 확인 전까지 ML은 남은 차이를 *Cd 보정배수*로 흡수한다(원인 설명이 아니라 보정)."""))
C.append(code('''# ±2 cm 내경 민감도 (기준 시료)
rows = diag[diag["가정"] == "(a) 칼럼내경"].set_index("조건")["예측시간[s]"]
print(rows.loc[["D=12 cm", "D=10 cm", "D=8 cm"]].round(3).to_string())'''))

C.append(md("### 5. 이론 vs 실험"))
C.append(code('''cmp_ = report.theory_vs_exp(tidy, cfg)
display(cmp_.round(3))
report.plot_theory_vs_exp(cmp_, cfg); plt.show()'''))

C.append(md("### 6. 물리 위 잔차 학습 (GP) 와 Cd-Re 그래프"))
C.append(code('''model = ml_model.HybridModel(cfg).fit(tidy)
print("학습 조건 수:", len(model.train), "| 보정배수 범위:", np.exp(model.train.y).min().round(2), "~", np.exp(model.train.y).max().round(2))
pts = report.cd_re_points(tidy, cfg, model)
report.plot_cd_re(pts, cfg); plt.show()'''))

C.append(md("### 7. Leave-one-shape-out 교차검증 (처음 보는 형상 일반화)"))
C.append(code('''cv = ml_model.loso(tidy, cfg)
display(ml_model.loso_summary(cv))
fig, ax = plt.subplots(figsize=(5.5, 5))
ax.errorbar(cv.t_hybrid, cv.t_meas, xerr=None, fmt="o", label="물리+ML (형상 제외 후 예측)")
ax.plot(cv.t_physics, cv.t_meas, "x", c="gray", label="물리모델")
lim = [0.8 * cv.t_meas.min(), 1.2 * max(cv.t_meas.max(), cv.t_physics.max())]
ax.plot(lim, lim, "k--", lw=1); ax.set(xscale="log", yscale="log", xlabel="예측 [s]", ylabel="실측 평균 [s]", title="LOSO"); ax.legend(fontsize=8)
config.stamp(fig, cfg); plt.show()'''))

C.append(md("### 8. 가상 시나리오: 유체·농도에 따른 형상별 침강속도 순위 (분리·분급 공정 논의용)\n같은 질량·같은 재질에서 형상만 달라도 종말속도가 달라진다. 순위가 농도에 따라 바뀌는지, 형상 간 속도비가 벌어지는 조건이 어디인지 본다."))
C.append(code('''sc = report.scenario_table(cfg, model)
report.plot_scenario(sc, cfg); plt.show()
report.plot_separation(cfg, model); plt.show()'''))

C.append(md("### 9. 인터랙티브 계산기 (형상·치수·재질·질량·유체·농도·온도)"))
C.append(code('''ui.launch(model, cfg)'''))

C.append(md("### 10. 요약 (한국어)"))
C.append(code('''base = diag[diag["가정"] == "기준"].iloc[0]
s = ml_model.loso_summary(cv)
pv = sc.pivot(index="shape", columns="wt", values="u_t_cm_s")
rat = [pv.loc["정육면체", w] / pv.loc["구", w] for w in (0, 70)]
fast = [pv[w].idxmax() for w in (0, 70)]
lines = [
    f"- 가정값 사용: 칼럼 내경 {cfg['experiment']['column_inner_diameter_cm']:g} cm, 온도 {cfg['experiment']['temperature_C']:g} °C, 정규 형상, 질량 {cfg['experiment']['sample_mass_g']:g} g.",
    f"- 진단: 클레이 구/DW 이론 낙하시간 {base['예측시간[s]']:.2f} s vs 실측 기준값 {cfg['reference_measurement']['time_s']} s. {verdict}",
    f"- 물리모델 오차(평균 절대 %): {s.loc['전체', '물리모델 MAPE[%]']}%, 물리+ML LOSO 오차: {s.loc['전체', '물리+ML MAPE[%]']}%.",
    f"- 시나리오({cfg['materials']['clay']['density']} g/cm3, {cfg['experiment']['sample_mass_g']:g} g): 구 대비 정육면체 속도비 {rat[0]:.2f}(DW) -> {rat[1]:.2f}(글리세린 70 wt%), 가장 빠른 형상 {fast[0]} -> {fast[1]}.",
    "- 한계: 낙하 중 자세(회전·표류)와 정규 형상 치수는 가정이며, ML 보정은 학습 범위(Re, 구형도) 밖에서 신뢰도가 낮다(예측 구간으로 표시).",
]
print("\\n".join(lines))
if IS_DEMO:
    print("\\n*** 주의: 이 요약은 DEMO 데이터 기반이므로 실험 결론으로 사용할 수 없음. data.xlsx 를 올려 다시 실행할 것. ***")'''))

nb = nbf.v4.new_notebook(cells=C)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "notebook.ipynb")
print("notebook.ipynb 생성")
