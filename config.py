"""config.yaml 로딩과 '가정값 사용' 표기. 내부는 SI, 입출력은 cm·g."""
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"


def load_config(path=None):
    return yaml.safe_load(Path(path or ROOT / "config.yaml").read_text(encoding="utf-8"))


def material_density(cfg, name_or_value):
    """재질 이름 또는 직접 입력한 밀도(g/cm3) -> kg/m3."""
    v = cfg["materials"][name_or_value]["density"] if isinstance(name_or_value, str) else name_or_value
    if v <= 0:
        raise ValueError("밀도는 양수")
    return v * 1000.0


def fall_distance(cfg):
    e = cfg["experiment"]
    return e["effective_fall_distance_m"] or e["fall_distance_m"]


def assumption_note(cfg):
    """모든 표/그래프에 붙일 한 줄. 가정값 사용 여부."""
    e = cfg["experiment"]
    return (f"가정값 사용: 칼럼 내경 {e['column_inner_diameter_cm']:g} cm, 온도 {e['temperature_C']:g} °C, "
            f"정규 형상(질량 {e['sample_mass_g']:g} g)")


def stamp(fig, cfg):
    fig.text(0.01, 0.005, assumption_note(cfg), fontsize=7, color="gray", ha="left", va="bottom")
    return fig


def setup_korean_font():
    """설치된 한글 폰트를 찾아 matplotlib 에 적용. Colab 은 먼저 `apt-get install fonts-nanum` 필요. 성공 여부 반환."""
    import matplotlib
    from matplotlib import font_manager as fm
    for p in ("/usr/share/fonts/truetype/nanum/NanumGothic.ttf",):      # Colab: apt-get install fonts-nanum 직후
        if Path(p).exists():
            fm.fontManager.addfont(p)
    names = {f.name for f in fm.fontManager.ttflist}
    for n in ("NanumGothic", "Malgun Gothic", "AppleGothic", "Noto Sans CJK KR", "Noto Sans KR"):
        if n in names:
            matplotlib.rcParams["font.family"] = n
            matplotlib.rcParams["axes.unicode_minus"] = False
            return True
    return False
