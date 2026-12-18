import triton as tr
import triton.language as tl

QT = 32


@tr.jit
def refine_groups_direct_ps(
    W,
    H,
    WORK,
    COUNT,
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
    """grouped_sd.refine_groups_direct verbatim except the penalty load uses PSTRIDE (published full-owner row pitch)."""
    pid = tl.program_id(0)
    s_ix = tl.arange(0, XS)
    cnt = tl.load(COUNT + s_ix, s_ix < NS, 0)
    bad = (s_ix < NS) & ((cnt < 0) | (cnt > V))
    if pid == 0:
        tl.atomic_or(ERR, tl.where(tl.sum(bad.to(tl.int32), 0) > 0, 1, 0))
        qi = tl.arange(0, MP)
        lq = tl.load(COUNT + qi // BH, qi < M, 0)
        tl.store(LEN + qi, tl.minimum(tl.maximum(lq, 0), V), qi < M)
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
        rr = group * BR + tl.arange(0, BR)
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


@tr.jit
def _sort_prologue_groups(
    LOC, SC, LDS, ROWS, VALS, IDS, VMAX, V, KS: tl.constexpr, BH: tl.constexpr
):
    """sortprologue._sort_prologue MODE 0 verbatim except ROWS read at the query tile's worklist ROWS + (r // BH) * V."""
    r = tl.program_id(0).to(tl.int64)
    o = tl.arange(0, KS)
    loc = tl.load(LOC + r * KS + o)
    ok = loc >= 0
    locc = tl.maximum(loc, 0).to(tl.int64)
    v = tl.load(SC + r * LDS + locc, ok, float("-inf"))
    v = tl.where(ok, v, float("-inf"))
    rid = tl.load(ROWS + (r // BH) * V + locc).to(tl.int64)
    rid = tl.minimum(tl.maximum(rid, 0), VMAX)
    before = (v[:, None] > v[None, :]) | (
        (v[:, None] == v[None, :]) & (o[:, None] < o[None, :])
    )
    rank = tl.sum(before.to(tl.int32), 0)
    sel = rank[None, :] == o[:, None]  # [position p, slot j]
    tl.store(VALS + r * KS + o, tl.max(tl.where(sel, v[None, :], float("-inf")), 1))
    tl.store(IDS + r * KS + o, tl.max(tl.where(sel, rid[None, :], -1), 1))


def ragged_groups(loc, sc, work_g, v, vals, ids, ks=32):
    """sortprologue.ragged with the group worklists WORK_G [nt * V] int32 (ks = policy_heads.KS = 32)."""
    _sort_prologue_groups[(loc.shape[0],)](
        loc, sc, sc.stride(0), work_g, vals, ids, v - 1, v, ks, QT, num_warps=1
    )
    return vals, ids
