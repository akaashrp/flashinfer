import triton as tr
import triton.language as tl


@tr.jit
def bound_with_nominees(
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
    OFFSETS,
    MAP,
    SEEDS,
    RESIDUAL,
    V: tl.constexpr,
    M: tl.constexpr,
    BV: tl.constexpr,
    QB: tl.constexpr,
    SAVE: tl.constexpr,
    NVT: tl.constexpr,
    MODE: tl.constexpr,
    PICKS: tl.constexpr,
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
    # First valid lane at the maximum rounded upper score in this tile.
    upper_max = tl.max(up, 0)
    lane = tl.min(tl.where(ok & (up == upper_max[None, :]), (vi % BV)[:, None], BV), 0)
    offset = (hi * NVT + pv) * PICKS
    tl.store(OFFSETS + offset, lane.to(tl.uint8), hi < M)
    if PICKS == 2:
        remaining = ok & ((vi % BV)[:, None] != lane[None, :])
        second_max = tl.max(tl.where(remaining, up, -float("inf")), 0)
        second = tl.min(
            tl.where(remaining & (up == second_max[None, :]), (vi % BV)[:, None], BV), 0
        )
        tl.store(OFFSETS + offset + 1, second.to(tl.uint8), hi < M)

    # Disjoint vocabulary words per bound tile, disjoint maps per query group.
    words = pv * (BV // 32) + tl.arange(0, BV // 32)
    tl.store(MAP + pq * (V // 32) + words, 0, words < V // 32)
    if pv == 0:
        tl.store(SEEDS + pq, 0)
        tl.store(RESIDUAL + pq, 0)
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
def refine_appended(
    W,
    H,
    WORK,
    COUNT,
    HOT,
    PEN,
    PSTRIDE,
    SC,
    LEN,
    ERR,
    V: tl.constexpr,
    D: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    BR: tl.constexpr,
    BD: tl.constexpr,
    BH: tl.constexpr,
    G: tl.constexpr,
    NS: tl.constexpr,
    XS: tl.constexpr,
    MP: tl.constexpr,
):
    pid = tl.program_id(0)
    s_ix = tl.arange(0, XS)
    cnt = tl.load(COUNT + s_ix, s_ix < NS, 0)
    hot = tl.load(HOT + s_ix, s_ix < NS, 0)
    bad = (s_ix < NS) & ((hot < 0) | (cnt < 0) | (hot + cnt > V))
    if pid == 0:
        tl.atomic_or(ERR, tl.where(tl.sum(bad.to(tl.int32), 0) > 0, 1, 0))
        qi = tl.arange(0, MP)
        lq = tl.load(COUNT + qi // BH, qi < M, 0)
        hq = tl.load(HOT + qi // BH, qi < M, 0)
        tl.store(LEN + qi, tl.minimum(tl.maximum(hq + lq, 0), V), qi < M)
    cnt = tl.where(bad, 0, cnt)
    tiles = (cnt + BR - 1) // BR
    cum = tl.cumsum(tiles, 0)
    start = cum - tiles
    total = tl.sum(tiles, 0)
    hd = tl.make_tensor_descriptor(
        H, shape=[M, D], strides=[D, 1], block_shape=[BH, BD]
    )
    for g in tl.range(pid, total, G):
        s = tl.sum(
            (cum <= g).to(tl.int32), 0
        )  # group of issued task g (empty groups are skipped)
        s_start = tl.sum(tl.where(s_ix == s, start, 0), 0)
        count = tl.sum(tl.where(s_ix == s, cnt, 0), 0)
        group = g - s_start
        hi = s * BH + tl.arange(0, BH)
        h0 = tl.sum(tl.where(s_ix == s, hot, 0), 0)
        count += h0
        rr = h0 + group * BR + tl.arange(0, BR)
        rows = tl.load(WORK + s * V + rr, rr < count, 0)
        rows = tl.minimum(rows, V - 1)
        acc = tl.zeros((BR, BH), tl.float32)
        for k in range(0, D, BD):
            ks = k + tl.arange(0, BD)
            w = tl.load(W + rows[:, None] * D + ks[None, :])
            h = hd.load([s * BH, k])
            acc = tl.dot(w, h.T, acc=acc)
        acc = acc.to(tl.bfloat16).to(tl.float32)
        ok = (rr < count)[:, None] & (hi < M)[None, :]
        pv = tl.load(PEN + (hi // N)[None, :] * PSTRIDE + rows[:, None], ok, 0.0)
        tl.store(SC + hi[None, :] * V + rr[:, None], acc + pv, ok)
