import diagnose


def test_diagnose_runs_and_reports():
    df, need, verdict = diagnose.run(verbose=False)
    base = df[df["가정"] == "기준"].iloc[0]
    assert 0.9 < base["예측시간[s]"] < 1.4                      # 이론 약 1.1 s
    assert need["Cd 배수"] > 2 and isinstance(verdict, str) and verdict   # 실측(2.6 s)과의 큰 불일치를 보고
    assert {"(a) 칼럼내경", "(b) 유효낙하거리", "(c) 가속구간"} <= set(df["가정"])
    a = df[df["가정"] == "(a) 칼럼내경"]["예측시간[s]"]
    assert a.iloc[0] < a.iloc[-1]                                # 벽효과: 내경이 작을수록 느림
