"""낙하시간 엑셀 -> tidy DataFrame(material, shape, fluid, trial, time_s).
셀 주소 하드코딩 없이 '재질 라벨', '형상 이름 셀', 'n회' 헤더, 유체 이름 행을 탐지한다. 빈 칸은 NaN."""
import re
import openpyxl
import pandas as pd

from config import OUT, load_config

MATERIALS = {"클레이": "clay", "본드": "bond"}
FLUID_ALIASES = {"dw": "DW", "glycerin": "Glycerin", "글리세린": "Glycerin"}
IGNORE_FROM_COL = 15            # O열(금속구 기준 데이터) 이후는 사용하지 않음


def _s(v):
    return v.strip() if isinstance(v, str) else ""


def _num(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return float("nan")
    return x if x > 0 else float("nan")


def parse(path=None, cfg=None):
    cfg = cfg or load_config()
    shapes = {v["ko"]: k for k, v in cfg["shapes"].items()}
    ws = openpyxl.load_workbook(path or cfg["data_file"], data_only=True).active
    cell = {(c.row, c.column): c.value for r in ws.iter_rows() for c in r
            if c.value is not None and c.column < IGNORE_FROM_COL}
    mat_rows = sorted((r, MATERIALS[_s(v)]) for (r, _), v in cell.items() if _s(v) in MATERIALS)
    if not mat_rows:
        raise ValueError("재질 라벨(클레이/본드)을 찾지 못함")

    rows = []
    for (r, c), v in sorted(cell.items()):
        name = re.sub(r"\(.*?\)", "", _s(v)).strip()                 # "구(본드)" -> "구"
        if name not in shapes:
            continue
        trials, cc = {}, c + 1                                        # 형상 셀 오른쪽의 "n회" 헤더
        while m := re.fullmatch(r"(\d+)\s*회", _s(cell.get((r, cc)))):
            trials[cc] = int(m[1])
            cc += 1
        if not trials:
            continue
        above = [m for mr, m in mat_rows if mr <= r]
        if not above:
            continue
        rr = r + 1                                                    # 아래로 유체 이름 행이 이어지는 동안
        while (fl := FLUID_ALIASES.get(_s(cell.get((rr, c))).lower())):
            for tc, tr in trials.items():
                rows.append((above[-1], shapes[name], fl, tr, _num(cell.get((rr, tc)))))
            rr += 1
    if not rows:
        raise ValueError("형상 이름 행을 찾지 못함")
    return pd.DataFrame(rows, columns=["material", "shape", "fluid", "trial", "time_s"])


def save_tidy(df, path=None):
    path = path or OUT / "tidy.csv"
    path.parent.mkdir(exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def summary(df):
    """조건별 n, 평균, 표준편차 (결측 무시)."""
    s = df.groupby(["material", "shape", "fluid"], sort=False).time_s.agg(n="count", mean="mean", std="std")
    return s[s.n > 0].reset_index()
