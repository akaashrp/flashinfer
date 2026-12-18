import triton as tr
import triton.language as tl


@tr.jit
def bound_w16_thr_ps(
    Y,
    WM,
    AF,
    HM,
    LO,
    UP,
    ROW,
    LOROW,
    REAL,
    PEN,
    PSTRIDE,
    TEMP,
    SUM,
    THR,
    V: tl.constexpr,
    M: tl.constexpr,
    BV: tl.constexpr,
    QB: tl.constexpr,
    SAVE: tl.constexpr,
    NVT: tl.constexpr,
    MODE: tl.constexpr,
):
    pv = tl.program_id(0)
    pq = tl.program_id(1)
    vi = pv * BV + tl.arange(0, BV)
    hi = pq * QB + tl.arange(0, QB)
    mv = vi < V
    mq = hi < M
    y = tl.load(Y + hi[None, :] * V + vi[:, None], mv[:, None] & mq[None, :], 0.0).to(
        tl.float32
    )
    s = tl.load(WM + vi * 4, vi < V, 1.0)
    af = tl.load(AF + vi, vi < V, 0.0)
    hn = tl.load(HM + hi * 4, hi < M, 0.0)
    c = y * s[:, None]
    error = (af[:, None] * hn[None, :] + 1.0e-6 * tl.abs(c)) * 1.00001 + 1.0e-25
    rel: tl.constexpr = 2.0**-8 / (1.0 - 2.0**-8)
    ab: tl.constexpr = 2.0**-120
    store = rel * tl.abs(c) * 1.00001 + ab
    error = error + store
    lo = (c - error).to(tl.bfloat16).to(tl.float32)
    up = (c + error).to(tl.bfloat16).to(tl.float32)
    real = tl.load(REAL)
    ok = (vi < V)[:, None] & (hi < real)[None, :]
    lo = tl.where(ok, lo, -float("inf"))
    up = tl.where(ok, up, -float("inf"))
    lmax = tl.max(lo, 0)
    tl.store(LO + pv * M + hi, lmax, hi < M)
    tl.store(UP + pv * M + hi, tl.max(up, 0), hi < M)
    tl.store(
        ROW + vi[:, None] * M + hi[None, :], up, (vi < V)[:, None] & (hi < M)[None, :]
    )
    if SAVE:
        tl.store(
            LOROW + vi[:, None] * M + hi[None, :],
            lo,
            (vi < V)[:, None] & (hi < M)[None, :],
        )
    # ---- added: penalised, tempered LSE pairs (jd_core convention: fl32(endpoint + pen) / T)
    pen = tl.load(PEN + hi[None, :] * PSTRIDE + vi[:, None], ok, 0.0)
    if MODE == 0:
        wt = lmax + tl.min(
            pen, 0
        )  # ok-masked pen: a real query's full 128-row tile, as tile_minpen
    else:
        wt = tl.max(lo + pen, 0)  # lo is -inf where not ok, so masked rows never win
    tl.store(THR + hi * NVT + pv, wt, hi < M)


@tr.jit
def bound_w16_thr_ps_live(
    Y,
    WM,
    AF,
    HM,
    LO,
    UP,
    ROW,
    LOROW,
    REAL,
    PEN,
    PSTRIDE,
    TEMP,
    SUM,
    THR,
    V: tl.constexpr,
    M: tl.constexpr,
    BV: tl.constexpr,
    QB: tl.constexpr,
    SAVE: tl.constexpr,
    NVT: tl.constexpr,
    MODE: tl.constexpr,
):
    pv = tl.program_id(0)
    pq = tl.program_id(1)
    vi = pv * BV + tl.arange(0, BV)
    hi = pq * QB + tl.arange(0, QB)
    mv = vi < V
    mq = hi < M
    y = tl.load(Y + hi[None, :] * V + vi[:, None], mv[:, None] & mq[None, :], 0.0).to(
        tl.float32
    )
    s = tl.load(WM + vi * 4, vi < V, 1.0)
    af = tl.load(AF + vi, vi < V, 0.0)
    hn = tl.load(HM + hi * 4, hi < M, 0.0)
    c = y * s[:, None]
    error = (af[:, None] * hn[None, :] + 1.0e-6 * tl.abs(c)) * 1.00001 + 1.0e-25
    rel: tl.constexpr = 2.0**-8 / (1.0 - 2.0**-8)
    ab: tl.constexpr = 2.0**-120
    store = rel * tl.abs(c) * 1.00001 + ab
    error = error + store
    lo = (c - error).to(tl.bfloat16).to(tl.float32)
    up = (c + error).to(tl.bfloat16).to(tl.float32)
    real = tl.load(REAL)
    ok = (vi < V)[:, None] & (hi < real)[None, :]
    lo = tl.where(ok, lo, -float("inf"))
    up = tl.where(ok, up, -float("inf"))
    lmax = tl.max(lo, 0)
    tl.store(
        ROW + vi[:, None] * M + hi[None, :], up, (vi < V)[:, None] & (hi < M)[None, :]
    )
    if SAVE:
        tl.store(
            LOROW + vi[:, None] * M + hi[None, :],
            lo,
            (vi < V)[:, None] & (hi < M)[None, :],
        )
    # ---- added: penalised, tempered LSE pairs (jd_core convention: fl32(endpoint + pen) / T)
    pen = tl.load(PEN + hi[None, :] * PSTRIDE + vi[:, None], ok, 0.0)
    if MODE == 0:
        wt = lmax + tl.min(
            pen, 0
        )  # ok-masked pen: a real query's full 128-row tile, as tile_minpen
    else:
        wt = tl.max(lo + pen, 0)  # lo is -inf where not ok, so masked rows never win
    tl.store(THR + hi * NVT + pv, wt, hi < M)
