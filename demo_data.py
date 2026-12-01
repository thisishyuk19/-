"""파서 테스트/노트북 시연용 '가짜' 엑셀 생성. 실측이 아니다 (DEMO)."""
import numpy as np
import openpyxl

from config import load_config
from fluids import config_fluid
from geometry import make_body
import physics as ph


def write_layout_xlsx(path, times_fn, drop=(), shift=(0, 0)):
    """times_fn(material, shape, fluid) -> [t1,t2,t3]. drop: 비울 (material,shape,fluid,trial)."""
    cfg = load_config()
    wb = openpyxl.Workbook()
    ws = wb.active
    r0, c0 = 1 + shift[0], 1 + shift[1]
    row = r0
    for mat_ko, mat in (("클레이", "clay"), ("본드", "bond")):
        ws.cell(row, c0, mat_ko)
        for kind, spec in cfg["shapes"].items():
            ws.cell(row, c0 + 1, spec["ko"])
            for i in range(3):
                ws.cell(row, c0 + 2 + i, f"{i+1}회")
            for k, fl in enumerate(("DW", "Glycerin")):
                ws.cell(row + 1 + k, c0 + 1, fl)
                for i, t in enumerate(times_fn(mat, kind, fl)):
                    if (mat, kind, fl, i + 1) not in drop:
                        ws.cell(row + 1 + k, c0 + 2 + i, t)
            row += 3
        row += 1
    for r in range(1, 6):                                          # O~S열: 금속구 기준 데이터(무시되어야 함)
        ws.cell(r, 15, "금속구" if r == 1 else 1.0)
        for c in range(16, 19):
            ws.cell(r, c, f"{c-15}회" if r == 1 else 9.9)
    wb.save(path)


def physics_times(truth_scale=1.0, noise=0.03, seed=0):
    """물리 모델 x 보정배수 + 잡음으로 만든 DEMO 시간."""
    cfg = load_config()
    rng = np.random.default_rng(seed)
    e = cfg["experiment"]

    def fn(mat, kind, fl):
        b = make_body(kind, cfg["materials"][mat]["density"] * 1000, mass=e["sample_mass_g"] * 1e-3,
                      **{k: v for k, v in cfg["shapes"][kind].items() if k != "ko"})
        c = truth_scale(b) if callable(truth_scale) else truth_scale
        t = ph.transit_time(b, config_fluid(cfg, fl), e["fall_distance_m"], 0.0,
                            e["column_inner_diameter_cm"] / 100, corr=c)
        return list(t * (1 + noise * rng.standard_normal(3)))
    return fn
