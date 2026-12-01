import math
import pytest
import config, fluids, geometry as g

CFG = config.load_config()


def test_water_and_glycerin():
    assert abs(fluids.water_density(22) - 997.77) < 0.1
    rho, mu = fluids.glycerin_water(30, 20)          # CRC: 1072 kg/m3, 2.50 cP
    assert abs(rho / 1072 - 1) < 0.005 and abs(mu / 2.5e-3 - 1) < 0.05
    rho50, mu50 = fluids.glycerin_water(50, 20)      # CRC: 1126 kg/m3, 6.0 cP
    assert abs(rho50 / 1126 - 1) < 0.005 and abs(mu50 / 6.0e-3 - 1) < 0.05
    assert fluids.glycerin_water(30, 40)[1] < fluids.glycerin_water(30, 20)[1]


def test_fluid_override():
    f = fluids.make_fluid("x", {"kind": "glycerin_water", "wt_pct": 30, "rho_g_cm3": 1.012, "mu_cP": None}, 22)
    assert f.rho == pytest.approx(1012) and f.mu == pytest.approx(fluids.glycerin_water(30, 22)[1])


@pytest.mark.parametrize("kind", ["sphere", "cube", "cylinder", "cone", "square_pyramid", "hemisphere", "octahedron", "ellipsoid"])
def test_volume_and_mass(kind):
    b = g.make_body(kind, 2810, mass=0.023)
    assert b.mesh.volume == pytest.approx(0.023 / 2810, rel=1e-3)
    assert b.mass == pytest.approx(0.023) and 0.5 < b.psi <= 1.0 + 1e-3 and b.aspect >= 1


def test_known_shapes():
    assert g.make_body("sphere", 2810, mass=0.023).psi > 0.998
    assert g.make_body("cube", 2810, mass=0.023).psi == pytest.approx(0.806, abs=0.002)
    assert g.make_body("octahedron", 2810, mass=0.023).psi == pytest.approx(0.846, abs=0.002)
    py = g.make_body("square_pyramid", 2810, mass=0.023)
    a, h = py.dims_mm["밑변"], py.dims_mm["높이"]
    assert h == pytest.approx(a / math.sqrt(2), rel=2e-3)
    cone = g.make_body("cone", 2810, mass=0.023).dims_mm
    assert cone["높이"] == pytest.approx(cone["밑면지름"], rel=1e-3)
    assert g.make_body("cylinder", 2810, mass=0.023).dims_mm["지름"] == 25.0


def test_modes_and_bond_volume():
    b = g.make_body("sphere", 1900, mass=0.023)
    assert b.volume * 1e6 == pytest.approx(12.1, abs=0.05)
    v = g.make_body("sphere", 1900, volume=b.volume)               # 부피 고정 모드
    assert v.mass == pytest.approx(0.023)
    with pytest.raises(ValueError):
        g.make_body("sphere", 1900)


def test_stl_roundtrip(tmp_path):
    import trimesh
    p = tmp_path / "box.stl"
    trimesh.creation.box((0.1, 0.2, 0.3)).export(p)
    b = g.make_body("stl", 2000, mass=0.05, stl_path=str(p))
    assert b.mesh.volume == pytest.approx(0.05 / 2000, rel=1e-6) and b.aspect > 2


def test_dimension_table():
    df = g.dimension_table(CFG)
    assert len(df) == 14 and (df["부피[cm3]"].between(8.1, 12.2)).all()
