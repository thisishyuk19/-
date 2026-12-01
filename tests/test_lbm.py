import pytest


def test_lbm_optional_import_and_voxel():
    """LBM 은 선택 기능: taichi 가 없어도 import 와 복셀화는 동작해야 한다."""
    import validate_lbm as v
    from geometry import make_body
    c, w, opp = v._lattice()
    assert len(c) == 19 and abs(sum(w) - 1) < 1e-12 and all(c[opp[i]] == tuple(-a for a in c[i]) for i in range(19))
    b = make_body("sphere", 2810, mass=0.023)
    m = v.voxelize(b.mesh, 12)
    assert abs((6 * m.sum() / 3.14159265) ** (1 / 3) - 12) < 12 * 0.15   # 복셀화 오차 허용(run_lbm 은 실제 복셀 수로 d_v 재계산)


@pytest.mark.skip(reason="느림(수 분). 직접 실행: python validate_lbm.py")
def test_lbm_sphere_drag():
    import validate_lbm as v
    from geometry import make_body
    r = v.validate(make_body("sphere", 2810, mass=0.023).mesh, 20.0)
    assert abs(r["err_pct"]) < 25
