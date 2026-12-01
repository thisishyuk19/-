import math
import data_parser as dp
import demo_data


def test_parse_layout_and_nan(tmp_path):
    p = tmp_path / "d.xlsx"
    drop = {("bond", "cone", "Glycerin", 2), ("clay", "cube", "DW", 3)}
    demo_data.write_layout_xlsx(p, lambda m, s, f: [2.0, 2.1, 2.2], drop=drop)
    df = dp.parse(p)
    assert len(df) == 84 and list(df.columns) == ["material", "shape", "fluid", "trial", "time_s"]
    assert df.time_s.count() == 82 and set(df.material) == {"clay", "bond"} and df["shape"].nunique() == 7
    assert math.isnan(df.query("material=='bond' and shape=='cone' and fluid=='Glycerin' and trial==2").time_s.iloc[0])
    assert (df.time_s.dropna() < 5).all()                       # O~S열 값(9.9)이 섞이지 않음


def test_layout_shift_and_summary(tmp_path):
    p = tmp_path / "d.xlsx"
    demo_data.write_layout_xlsx(p, lambda m, s, f: [2.0, 2.1, 2.2], shift=(3, 1))   # 행·열이 밀려도 동작
    df = dp.parse(p)
    s = dp.summary(df)
    assert len(df) == 84 and len(s) == 28 and abs(s["mean"].iloc[0] - 2.1) < 1e-9 and s.n.eq(3).all()
    out = dp.save_tidy(df, tmp_path / "tidy.csv")
    assert out.exists()
