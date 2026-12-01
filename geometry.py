"""trimesh 기반 파라메트릭 형상. 모든 크기는 '부피'를 만족하도록 결정한다(내부 SI)."""
from dataclasses import dataclass, field
import math
import numpy as np
import pandas as pd
import trimesh
from scipy.spatial import ConvexHull

from config import material_density

SQ2 = math.sqrt(2)


def _dims(kind, V, o):
    """해석적 치수 [m]. 반환: (dict, 메쉬 생성 함수)."""
    if kind == "sphere":
        r = (3 * V / (4 * math.pi)) ** (1 / 3)
        return {"지름": 2 * r}, lambda: trimesh.creation.icosphere(5, r)
    if kind == "cube":
        a = V ** (1 / 3)
        return {"변": a}, lambda: trimesh.creation.box((a, a, a))
    if kind == "cylinder":
        d = o.get("diameter_mm", 25) * 1e-3
        h = V / (math.pi * d * d / 4)
        return {"지름": d, "높이": h}, lambda: trimesh.creation.cylinder(d / 2, h, sections=128)
    if kind == "cone":
        k = o.get("height_over_diameter", 1.0)           # h = k*D
        d = (12 * V / (math.pi * k)) ** (1 / 3)
        return {"밑면지름": d, "높이": k * d}, lambda: trimesh.creation.cone(d / 2, k * d, sections=128)
    if kind == "square_pyramid":
        k = o.get("height_over_edge", 1 / SQ2)           # h = k*a, 기본: 모든 모서리 동일
        a = (3 * V / k) ** (1 / 3)
        h = k * a
        pts = [(a / 2, a / 2, 0), (-a / 2, a / 2, 0), (-a / 2, -a / 2, 0), (a / 2, -a / 2, 0), (0, 0, h)]
        return {"밑변": a, "높이": h}, lambda: trimesh.convex.convex_hull(np.array(pts, float))
    if kind == "hemisphere":
        r = (3 * V / (2 * math.pi)) ** (1 / 3)

        def build():
            th = np.linspace(0, math.pi / 2, 41)[:, None]          # 위도 0(극)~90°(적도)
            ph = np.linspace(0, 2 * math.pi, 120, endpoint=False)[None, :]
            pts = np.c_[(r * np.sin(th) * np.cos(ph)).ravel(), (r * np.sin(th) * np.sin(ph)).ravel(),
                        (r * np.cos(th) * np.ones_like(ph)).ravel()]
            return trimesh.convex.convex_hull(pts)
        return {"지름": 2 * r, "높이": r}, build
    if kind == "octahedron":
        a = (3 * V / SQ2) ** (1 / 3)
        s = a / SQ2
        pts = [(s, 0, 0), (-s, 0, 0), (0, s, 0), (0, -s, 0), (0, 0, s), (0, 0, -s)]
        return {"모서리": a, "꼭짓점간거리": 2 * s}, lambda: trimesh.convex.convex_hull(np.array(pts, float))
    if kind == "ellipsoid":
        p, q = o.get("b_over_a", 1.0), o.get("c_over_a", 0.5)   # 반축 비율 b/a, c/a
        a = (3 * V / (4 * math.pi * p * q)) ** (1 / 3)

        def build():
            m = trimesh.creation.icosphere(5, 1.0)
            m.apply_scale([a, a * p, a * q])
            return m
        return {"축a": 2 * a, "축b": 2 * a * p, "축c": 2 * a * q}, build
    raise ValueError(f"알 수 없는 형상: {kind}")


@dataclass
class Body:
    kind: str
    mass: float                 # kg
    volume: float               # m3
    density: float              # kg/m3
    mesh: trimesh.Trimesh = field(repr=False)
    dims_mm: dict = field(default_factory=dict)
    d_v: float = 0.0            # 등가구직경 m
    area: float = 0.0           # 표면적 m2
    psi: float = 1.0            # 구형도
    aspect: float = 1.0         # 종횡비(OBB 최대/최소)
    a_proj: float = 1.0         # 최대 투영면적 / 등가구 투영면적
    a_proj_min: float = 1.0


def _proj_areas(mesh, n=200):
    """볼록껍질 투영면적(여러 방향). 비볼록 STL은 근사."""
    v = mesh.convex_hull.vertices
    i = np.arange(n) + 0.5
    phi, th = math.pi * (1 + 5 ** 0.5) * i, np.arccos(1 - 2 * i / n)
    dirs = np.c_[np.cos(phi) * np.sin(th), np.sin(phi) * np.sin(th), np.cos(th)]
    out = []
    for d in dirs:
        u = np.cross(d, [1, 0, 0] if abs(d[0]) < 0.9 else [0, 1, 0])
        u /= np.linalg.norm(u)
        w = np.cross(d, u)
        out.append(ConvexHull(np.c_[v @ u, v @ w]).volume)   # 2D에서 volume = 면적
    return np.array(out)


def make_body(kind, density, mass=None, volume=None, stl_path=None, **opts):
    """질량 고정(mass 지정) 또는 부피 고정(volume 지정) 모드. 단위 kg, m3, kg/m3."""
    if (mass is None) == (volume is None):
        raise ValueError("mass 또는 volume 중 하나만 지정")
    if mass is not None:
        volume = mass / density
    else:
        mass = volume * density
    if kind == "stl":
        mesh = trimesh.load(stl_path, force="mesh")
        if not mesh.is_watertight:
            raise ValueError("STL이 닫힌 메쉬(watertight)가 아님")
        mesh.apply_scale((volume / abs(mesh.volume)) ** (1 / 3))
        dims = {"bbox": tuple(mesh.extents)}
    else:
        dims, build = _dims(kind, volume, opts)
        mesh = build()
        mesh.apply_scale((volume / abs(mesh.volume)) ** (1 / 3))   # 테셀레이션 오차 제거
    mesh.apply_translation(-mesh.center_mass)
    V, S = abs(mesh.volume), mesh.area
    d_v = (6 * V / math.pi) ** (1 / 3)
    areas = _proj_areas(mesh) / (math.pi * d_v ** 2 / 4)
    ext = np.sort(mesh.bounding_box_oriented.primitive.extents)
    return Body(kind, mass, volume, density, mesh,
                {k: (np.round(np.array(v) * 1e3, 2).tolist() if isinstance(v, tuple) else round(v * 1e3, 2))
                 for k, v in dims.items()},
                d_v, S, math.pi ** (1 / 3) * (6 * V) ** (2 / 3) / S, ext[-1] / ext[0],
                areas.max(), areas.min())


def dimension_table(cfg, materials=("clay", "bond")):
    """config 의 정규 형상 치수표 (mm, cm3)."""
    m = cfg["experiment"]["sample_mass_g"] * 1e-3
    rows = []
    for mat in materials:
        for kind, spec in cfg["shapes"].items():
            opts = {k: v for k, v in spec.items() if k != "ko"}
            b = make_body(kind, material_density(cfg, mat), mass=m, **opts)
            rows.append({"재질": mat, "형상": spec["ko"], "부피[cm3]": b.volume * 1e6,
                         "치수[mm]": ", ".join(f"{k} {v}" for k, v in b.dims_mm.items()),
                         "d_v[mm]": b.d_v * 1e3, "구형도": b.psi, "종횡비": b.aspect, "A_proj비": b.a_proj})
    return pd.DataFrame(rows).round(3)
