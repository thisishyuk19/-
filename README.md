# 단일구 침강속도 예측 (화공생물공학실험 6번 추가실험)

임의 형상·물성·유체에서 종말속도와 센서 구간(1 m) 통과시간을 예측한다. 물리모델(ODE) 위에 GP 잔차 학습을 얹은 구조이며 모두 오픈소스(numpy/scipy/trimesh/scikit-learn)다.

## Colab에서 쓰기
1. `notebook.ipynb`를 Colab에서 열고 위에서부터 실행 (설치·저장소 clone·GPU 확인 셀 포함).
2. `data.xlsx`를 업로드. **없으면 DEMO(가짜) 데이터로 시연하며 결과에 경고가 표시된다.**
3. 가정값은 `config.yaml` 한 곳에서만 수정.

## 구성
| 파일 | 역할 |
|---|---|
| `config.yaml`, `config.py` | 모든 가정값, '가정값 사용' 표기 |
| `fluids.py` | 물·글리세린 수용액(Cheng 2008 점도), 단순 유체 사전, 농도·온도 입력, 실측 비중 덮어쓰기 |
| `geometry.py` | trimesh 형상(구·정육면체·원기둥·원뿔·사각뿔·반구·정팔면체·타원체·STL), 구형도·종횡비·투영면적, 질량/부피 고정 모드 |
| `physics.py` | 중력-부력-항력(+added mass) ODE, Clift-Gauvin / Haider-Levenspiel, 벽효과, 구간 통과시간 |
| `diagnose.py` | 이론 vs 실측(2.6 s) 진단: 벽효과 / 유효거리 / 가속구간 / 시료 밀도 |
| `data_parser.py` | 엑셀 -> tidy CSV (레이아웃 탐지, O~S열 제외, 빈 셀 NaN) |
| `ml_model.py` | log(Cd 보정배수) GP, leave-one-shape-out, 불확실성 |
| `validate_lbm.py` | (선택, 기본 OFF) Taichi 3D LBM 항력 검증 |
| `ui.py`, `report.py`, `notebook.ipynb` | ipywidgets UI, 표·그래프, 전체 흐름 (`python make_notebook.py`로 재생성) |

테스트: `pytest -q` (느린 LBM 항력 테스트는 skip).

## 알아둘 점
- 실측 파일이 저장소에 없어서 모든 테스트는 가짜 엑셀/물리모델 생성 데이터로 한다. 실측 결과는 data.xlsx를 넣어야 나온다.
- 물성 상관식은 CRC 표와 대조(30·50 wt%, 20 °C에서 밀도 0.2 %, 점도 2~5 % 이내).
- `diagnose.py` 기준 클레이 구/DW의 이론 낙하시간은 약 1.1 s로 실측 약 2.6 s와 2배 이상 차이난다. 벽효과(내경 ±2 cm)·유효거리·가속구간으로는 설명되지 않는다 (자세한 표는 실행 결과 참조).
