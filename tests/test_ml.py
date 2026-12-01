import numpy as np
import pytest
import config, demo_data, ml_model as ml, data_parser as dp

CFG = config.load_config()


@pytest.fixture(scope="module")
def tidy(tmp_path_factory):
    p = tmp_path_factory.mktemp("d") / "d.xlsx"
    # 진짜 보정이 구형도에 완만하게 의존한다고 가정한 DEMO (ML 이 이를 재현하는지 확인)
    demo_data.write_layout_xlsx(p, demo_data.physics_times(lambda b: 1.0 + 3.0 * (1 - b.psi), noise=0.02))
    return dp.parse(p)


def test_implied_correction_recovers_truth(tidy):
    tr = ml.build_training(tidy, CFG)
    assert len(tr) == 28 and np.isfinite(tr.y).all()
    sph = tr.query("shape=='sphere' and fluid=='DW' and material=='clay'").y.iloc[0]
    assert abs(sph) < 0.1                                            # 구: 진짜 보정 1.0 -> log 약 0


def test_loso_beats_physics_and_gives_uncertainty(tidy):
    r = ml.loso(tidy, CFG)
    assert r["shape"].nunique() == 7 and (r.sd_log_corr > 0).all()
    assert r.err_hybrid_pct.abs().mean() < r.err_physics_pct.abs().mean()
    assert "전체" in ml.loso_summary(r).index


def test_hybrid_predict_unseen_and_interval(tidy):
    from geometry import make_body
    from fluids import make_fluid
    m = ml.HybridModel(CFG).fit(tidy)
    b = make_body("ellipsoid", 2200, mass=0.03, b_over_a=1.0, c_over_a=0.5)
    p = m.predict(b, make_fluid("g50", {"kind": "glycerin_water", "wt_pct": 50}, 22))
    assert p["t_lo"] <= p["t"] <= p["t_hi"] and p["u_t"] > 0 and p["log_corr_sd"] > 0
    assert ml.HybridModel(CFG).predict(b, make_fluid("w", {"kind": "water"}, 22))["corr"] == 1.0   # 학습 전 = 물리
