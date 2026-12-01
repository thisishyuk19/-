import ui, config

CFG = config.load_config()


def test_simulate_and_compare():
    f = ui.get_fluid("glycerin", 22, 30)
    r = ui.simulate("sphere", 2.81, f, mass_g=23, cfg=CFG)
    assert r["u_t"] > 0 and r["t"] > 1.0 / r["u_t"] and r["curve"][1][-1] > 0
    assert ui.simulate("cube", 0.5, f, mass_g=23, cfg=CFG)["floats"]
    comp = ui.compare_shapes(2.81, f, 23, cfg=CFG)
    assert len(comp) == 7 and comp["구"]["u_t"] > comp["사각뿔"]["u_t"]      # 구형도 큰 쪽이 빠름
    v = ui.simulate("ellipsoid", 2.0, ui.get_fluid("olive_oil", 20), volume_cm3=10, cfg=CFG, c_over_a=0.4)
    assert v["body"].mass == v["body"].volume * 2000
    ui.plot(r, comp, CFG)


def test_density_and_viscosity_ordering():
    cl = ui.simulate("sphere", 2.81, ui.get_fluid("DW", 22), mass_g=23, cfg=CFG)
    gl = ui.simulate("sphere", 2.81, ui.get_fluid("glycerin", 22, 60), mass_g=23, cfg=CFG)
    assert gl["u_t"] < cl["u_t"] and gl["t"] > cl["t"]
