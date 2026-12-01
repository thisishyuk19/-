import math
import pytest
import fluids, geometry as g, physics as p


def _sphere(d, rho_p):
    return g.make_body("sphere", rho_p, volume=math.pi * d ** 3 / 6)


def test_drag_laws():
    for Re in (1, 10, 100, 500):
        assert p.cd_schiller_naumann(Re) == pytest.approx(p.cd_clift_gauvin(Re), rel=0.1)
    for Re in (0.1, 1, 10, 100, 1e3, 1e4):
        assert p.cd_haider_levenspiel(Re, 1.0) == pytest.approx(p.cd_clift_gauvin(Re), rel=0.12)
    assert p.cd_haider_levenspiel(100, 0.7) > p.cd_haider_levenspiel(100, 1.0)   # 비구형 -> 항력 증가
    assert p.cd_clift_gauvin(1e4) == pytest.approx(0.4, abs=0.1)


def test_wall_factor():
    assert p.wall_factor(0.0, 1, "haberman_munroe") == 1.0
    fs = [p.wall_factor(l, 0.01) for l in (0.05, 0.1, 0.2, 0.3)]
    assert fs == sorted(fs, reverse=True) and all(0 < f < 1 for f in fs)
    assert p.wall_factor(0.1, 0.01, "haberman_munroe") == pytest.approx(0.78, abs=0.03)   # Haberman-Sayre 문헌값
    assert p.wall_factor(0.1, 1e5) == pytest.approx(1 - 0.1 ** 1.5, abs=1e-3)               # Munroe
    assert p.wall_factor(0.1, 1, "none") == 1.0


def test_stokes_limit():
    f = fluids.custom_fluid("glycerol", 1.26, 1410)
    b = _sphere(1e-3, 2500)
    ut, Re, _ = p.terminal_velocity(b, f)
    stokes = (b.mass - f.rho * b.volume) * p.G / (3 * math.pi * f.mu * b.d_v)
    assert Re < 0.01 and ut == pytest.approx(stokes, rel=0.01)


def test_newton_regime_and_terminal():
    w = fluids.custom_fluid("w", 0.998, 1.0)
    b = _sphere(0.025, 2810)
    ut, Re, cd = p.terminal_velocity(b, w)                      # 벽 없음
    assert Re > 1e4 and cd == pytest.approx(0.47, abs=0.05)
    assert ut == pytest.approx(math.sqrt(4 * p.G * b.d_v * (2810 / 998 - 1) / (3 * cd)), rel=1e-6)
    assert p.terminal_velocity(b, w, D=0.1)[0] < ut             # 벽효과는 속도를 줄임


def test_transit_time_is_not_L_over_ut():
    w = fluids.custom_fluid("w", 0.998, 1.0)
    b = _sphere(0.025, 2810)
    ut = p.terminal_velocity(b, w, 0.1)[0]
    t = p.transit_time(b, w, 1.0, 0.0, 0.1)
    assert t > 1.0 / ut * 1.05                                   # 정지 출발 -> 가속구간만큼 느림
    assert p.transit_time(b, w, 1.0, 1.0, 0.1) == pytest.approx(1.0 / ut, rel=0.02)   # 충분히 위에서 놓으면 L/u_t


def test_ode_curve_reaches_terminal():
    f = fluids.custom_fluid("glycerol", 1.26, 1410)
    b = _sphere(3e-3, 7800)
    ut = p.terminal_velocity(b, f)[0]
    t, x, u = p.fall_curve(b, f, 20.0)
    assert u[-1] == pytest.approx(ut, rel=1e-3) and (x[1:] >= x[:-1]).all()


def test_correction_factor_and_floating():
    w = fluids.custom_fluid("w", 0.998, 1.0)
    b = _sphere(0.025, 2810)
    assert p.transit_time(b, w, corr=2.0) > p.transit_time(b, w, corr=1.0)
    with pytest.raises(ValueError):
        p.terminal_velocity(g.make_body("sphere", 500, mass=0.01), w)
