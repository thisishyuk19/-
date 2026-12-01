"""[선택, 기본 OFF] Taichi 3D LBM(D3Q19, BGK)으로 고정된 물체 주위 유동의 항력계수를 계산해 Re<100 에서 물리모델 Cd 와 비교.
실행: python validate_lbm.py   (taichi 미설치/실패 시 안내만 출력하고 종료)
한계: 계단형 벽(bounce-back), 측면 주기경계, 물체 방향 고정 -> 검증 결과: 구 Re=20, 지름 약 11칸에서 Clift-Gauvin 대비 +15 % (해상도를 높이면 줄어듦). 정성 검증용 도구."""
import math
import numpy as np


def _lattice():
    c = [(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if 0 < abs(x) + abs(y) + abs(z) < 3]
    c = [(0, 0, 0)] + c                                     # 19 방향
    w = [1 / 3] + [1 / 18 if sum(map(abs, v)) == 1 else 1 / 36 for v in c[1:]]
    opp = [c.index((-a, -b, -d)) for a, b, d in c]
    return c, w, opp


def voxelize(mesh, d_cells):
    """메쉬 -> bool 격자. 등가구직경이 d_cells 칸이 되도록 pitch 결정."""
    d_v = (6 * abs(mesh.volume) / math.pi) ** (1 / 3)
    return np.asarray(mesh.voxelized(d_v / d_cells).fill().matrix, bool)


def run_lbm(solid, Re, U=0.08, box=(10, 6, 6), steps=9000, avg=1500):
    """solid: bool 3D (x=유동방향). 반환 (Cd, d_v_cells, Re_실제, 수렴오차)."""
    import taichi as ti
    try:
        ti.init(arch=ti.gpu, default_fp=ti.f32, log_level=ti.ERROR)
    except Exception:
        ti.init(arch=ti.cpu, default_fp=ti.f32, log_level=ti.ERROR)
    dv = (6 * solid.sum() / math.pi) ** (1 / 3)
    nu = U * dv / Re
    tau = 3 * nu + 0.5
    if tau < 0.53:
        raise ValueError("tau 가 너무 작음(불안정): 해상도를 낮추거나 Re 를 올리세요")
    nx, ny, nz = (int(b * dv) for b in box)
    nx, ny, nz = nx + nx % 2, ny + ny % 2, nz + nz % 2
    c, w, opp = _lattice()
    C, W, O = ti.Vector.field(3, ti.i32, 19), ti.field(ti.f32, 19), ti.field(ti.i32, 19)
    for i in range(19):
        C[i], W[i], O[i] = c[i], w[i], opp[i]
    f, f2 = (ti.Vector.field(19, ti.f32, (nx, ny, nz)) for _ in range(2))
    mask = ti.field(ti.i32, (nx, ny, nz))
    force = ti.field(ti.f32, ())
    m = np.zeros((nx, ny, nz), np.int32)
    sx, sy, sz = solid.shape
    x0, y0, z0 = int(2.5 * dv), (ny - sy) // 2, (nz - sz) // 2
    m[x0:x0 + sx, y0:y0 + sy, z0:z0 + sz] = solid
    mask.from_numpy(m)

    @ti.func
    def feq(i, rho, u):
        cu = C[i].cast(ti.f32).dot(u)
        return W[i] * rho * (1 + 3 * cu + 4.5 * cu * cu - 1.5 * u.dot(u))

    @ti.kernel
    def init():
        for x, y, z in f:
            for i in ti.static(range(19)):
                f[x, y, z][i] = feq(i, 1.0, ti.Vector([U, 0.0, 0.0]))

    @ti.kernel
    def collide():
        for x, y, z in f:
            if mask[x, y, z] == 0:
                rho, mom = 0.0, ti.Vector([0.0, 0.0, 0.0])
                for i in ti.static(range(19)):
                    rho += f[x, y, z][i]
                    mom += f[x, y, z][i] * C[i].cast(ti.f32)
                u = mom / rho
                for i in ti.static(range(19)):
                    f[x, y, z][i] += (feq(i, rho, u) - f[x, y, z][i]) / tau

    @ti.kernel
    def stream():
        force[None] = 0.0
        for x, y, z in f:
            if mask[x, y, z] == 0:
                for i in ti.static(range(19)):
                    sx_, sy_, sz_ = x - C[i][0], (y - C[i][1]) % ny, (z - C[i][2]) % nz
                    sx_ = ti.min(ti.max(sx_, 0), nx - 1)
                    if mask[sx_, sy_, sz_] == 1:                 # 고체에서 오는 입자 -> 반사
                        f2[x, y, z][i] = f[x, y, z][O[i]]
                        ti.atomic_add(force[None], 2.0 * f[x, y, z][O[i]] * C[O[i]][0])
                    else:
                        f2[x, y, z][i] = f[sx_, sy_, sz_][i]
        for y, z in ti.ndrange(ny, nz):                          # 유입: 평형분포, 유출: 영구배
            for i in ti.static(range(19)):
                f2[0, y, z][i] = feq(i, 1.0, ti.Vector([U, 0.0, 0.0]))
                f2[nx - 1, y, z][i] = f2[nx - 2, y, z][i]

    @ti.kernel
    def swap():                                                  # 커널은 필드를 고정 참조하므로 파이썬 swap 대신 복사
        for x, y, z in f:
            f[x, y, z] = f2[x, y, z]

    init()
    hist = []
    for s in range(steps):
        collide()
        stream()
        swap()
        if s >= steps - avg:
            hist.append(force[None])
    F = np.array(hist)
    Cd = 2 * F.mean() / (U * U * math.pi * dv ** 2 / 4)
    drift = abs(F[: avg // 2].mean() - F[avg // 2:].mean()) / abs(F.mean())
    return Cd, dv, U * dv / nu, drift


def validate(mesh, Re=20.0, d_cells=12, **kw):
    """mesh 의 LBM Cd 와 물리모델(구: Clift-Gauvin, 비구형: Haider-Levenspiel) Cd 비교."""
    import trimesh
    import physics as ph
    S = mesh.area
    psi = math.pi ** (1 / 3) * (6 * abs(mesh.volume)) ** (2 / 3) / S
    Cd, dv, Re_a, drift = run_lbm(voxelize(mesh, d_cells), Re, **kw)
    ref = ph.cd_base(Re_a, psi)
    return dict(Re=Re_a, Cd_lbm=Cd, Cd_model=ref, err_pct=100 * (Cd / ref - 1), drift=drift, psi=psi, d_cells=dv)


if __name__ == "__main__":
    try:
        import taichi  # noqa: F401
        import trimesh
        from geometry import make_body
        for kind in ("sphere", "cube"):
            b = make_body(kind, 2810, mass=0.023)
            for Re in (10, 30):
                r = validate(b.mesh, Re)
                print(f"{kind:7s} Re={r['Re']:5.1f}  Cd_LBM={r['Cd_lbm']:.2f}  Cd_model={r['Cd_model']:.2f}  "
                      f"오차 {r['err_pct']:+.0f}%  (수렴 drift {100*r['drift']:.1f}%)")
        print("주의: 정육면체는 한 면이 유동에 수직인 방향 고정 결과라 모델(방향 평균)과 다를 수 있음")
    except ImportError as e:
        print("taichi/trimesh 미설치 - LBM 검증 건너뜀:", e)
    except Exception as e:                                       # 설치·GPU·불안정 등 어떤 실패도 전체를 깨지 않음
        print("LBM 검증 실패(무시 가능):", repr(e))
