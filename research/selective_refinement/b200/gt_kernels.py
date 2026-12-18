import triton as tr
import triton.language as tl

from floor_select import _key, _first_ks


@tr.jit
def select_rows_tiles_xmax(
    UP,
    G,
    GS: tl.constexpr,
    WORLD: tl.constexpr,
    BEST,
    WORK,
    COUNT,
    REAL,
    V: tl.constexpr,
    M: tl.constexpr,
    R: tl.constexpr,
    QC: tl.constexpr,
    NQ: tl.constexpr,
):
    vi = tl.program_id(0) * R + tl.arange(0, R)
    real = tl.load(REAL)
    for q in tl.static_range(NQ):
        hi = q * QC + tl.arange(0, QC)
        up = tl.load(
            UP + vi[:, None] * M + hi[None, :],
            (vi < V)[:, None] & (hi < M)[None, :],
            -float("inf"),
        ).to(tl.float32)
        best = tl.load(G + hi * GS, hi < M, float("inf"))
        for w in tl.static_range(1, WORLD):
            best = tl.maximum(
                best,
                tl.load(G + hi * GS + w * 4, hi < M, float("inf")),
                propagate_nan=tl.PropagateNan.ALL,
            )
        if tl.program_id(0) == 0:
            tl.store(BEST + hi, best, hi < M)
        best = tl.where(hi < real, best, float("inf"))
        hits = tl.sum((up >= best[None, :]).to(tl.int32), 1)
        keep = (hits > 0) & (vi < V)
        local = tl.cumsum(keep.to(tl.int32), 0) - 1
        n = tl.sum(keep.to(tl.int32), 0)
        base = tl.atomic_add(COUNT + q, n, sem="relaxed")
        tl.store(WORK + q * V + base + local, vi, keep)


@tr.jit
def floor_select_k_groups(
    SC,
    LDS,
    LEN,
    BEST,
    REAL,
    ROWS,
    WSV,
    WSI,
    VALS,
    IDS,
    OVF,
    VMAX,
    VCAP,
    V: tl.constexpr,
    BH: tl.constexpr,
    KS: tl.constexpr,
    CAP: tl.constexpr,
    BLK: tl.constexpr,
):
    MINK: tl.constexpr = -9223372036854775807
    q = tl.program_id(0)
    n = tl.minimum(tl.maximum(tl.load(LEN + q), 0), VCAP)
    real = tl.load(REAL)
    t = tl.load(BEST + q)
    t = tl.where(q < real, t, float("inf"))
    row = SC + q.to(tl.int64) * LDS
    ob = tl.arange(0, BLK)
    base = 0
    for s in range(0, n, BLK):  # pass 1: count and compact z >= T in column order
        o = s + ob
        m = o < n
        z = tl.load(row + o, m, float("-inf"))
        hit = m & (z >= t)
        pos = base + tl.cumsum(hit.to(tl.int32), 0) - 1
        st = hit & (pos < CAP)
        tl.store(WSV + q * CAP + pos, z, st)
        tl.store(WSI + q * CAP + pos, o, st)
        base += tl.sum(hit.to(tl.int32), 0)
    tl.debug_barrier()  # CTA barrier: WS scatter -> cross-lane reload
    r0 = tl.minimum(tl.maximum(tl.load(ROWS + (q // BH) * V), 0), VMAX).to(
        tl.int64
    )  # empty-slot ID, as the mode-0 prologue
    if base <= CAP:
        tl.store(OVF + q, 0)
        k = tl.arange(0, CAP)
        ok = k < base
        v = tl.load(WSV + q * CAP + k, ok, 0.0)
        c = tl.load(WSI + q * CAP + k, ok, 0)
        keys = tl.where(ok, _key(v, c), MINK)
        top = _first_ks(tl.sort(keys, descending=True), CAP, KS)
        nvalid = tl.minimum(base, KS)
    else:
        tl.store(OVF + q, 1)  # per-row recovery: bounded sort/merge over own SC row
        top = tl.full([KS], MINK, tl.int64)
        for s in range(0, n, BLK):
            o = s + ob
            m = o < n
            z = tl.load(row + o, m, 0.0)
            ck = _first_ks(
                tl.sort(tl.where(m, _key(z, o), MINK), descending=True), BLK, KS
            )
            both = tl.reshape(tl.join(top, ck), [2 * KS])
            top = _first_ks(tl.sort(both, descending=True), 2 * KS, KS)
        nvalid = KS
    j = tl.arange(0, KS)
    valid = j < nvalid
    hi32 = (top >> 32) + 0x80000000  # decode: order -> IEEE bits -> float
    bits = tl.where(hi32 >= 0x80000000, hi32 - 0x80000000, 0xFFFFFFFF - hi32)
    val = bits.to(tl.uint32).to(tl.int32, bitcast=True).to(tl.float32, bitcast=True)
    col = (0xFFFFFFFF - (top & 0xFFFFFFFF)).to(tl.int32)
    rid = tl.load(ROWS + (q // BH) * V + tl.where(valid, col, 0), valid, 0)
    rid = tl.where(valid, tl.minimum(tl.maximum(rid, 0), VMAX).to(tl.int64), r0)
    tl.store(VALS + q * KS + j, tl.where(valid, val, float("-inf")))
    tl.store(IDS + q * KS + j, rid)
