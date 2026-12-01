import config, demo_data, data_parser as dp, report

CFG = config.load_config()


def test_report_functions(tmp_path):
    p = tmp_path / "d.xlsx"
    demo_data.write_layout_xlsx(p, demo_data.physics_times(1.5, 0.02))
    tidy = dp.parse(p)
    t = report.mean_std_table(tidy, CFG)
    assert len(t) == 28 and "±" in t["평균±표준편차[s]"].iloc[0]
    v = report.theory_vs_exp(tidy, CFG)
    assert (v.ratio > 1).all()                                    # 진짜 보정 1.5배 -> 실험이 이론보다 느림
    report.plot_theory_vs_exp(v, CFG)
    report.plot_cd_re(report.cd_re_points(tidy, CFG), CFG)
    s = report.scenario_table(CFG, wt=(0, 30, 60))
    assert len(s) == 21
    for shp, g in s.groupby("shape"):
        assert g.u_t_cm_s.is_monotonic_decreasing                 # 농도(점도)↑ -> 침강속도↓
    report.plot_scenario(s, CFG)
    report.plot_separation(CFG)
