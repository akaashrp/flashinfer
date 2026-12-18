import triton as tr
import triton.language as tl


@tr.jit
def kth_cutoff_reset(
    THR,
    BEST,
    COUNT,
    ERR,
    REAL,
    M: tl.constexpr,
    NVT: tl.constexpr,
    X: tl.constexpr,
    K: tl.constexpr,
):
    row = tl.program_id(0)
    i = tl.arange(0, X)
    x = tl.load(THR + row * NVT + i, i < NVT, -float("inf"))
    xs = tl.sort(x, descending=True)
    kth = tl.max(
        tl.where(i == K - 1, xs, -float("inf")), 0
    )  # the K-th largest with multiplicity, sign of zero kept
    tl.store(BEST + row, kth)
    if row == 0:
        real = tl.load(REAL)
        tl.store(COUNT, 0)
        tl.atomic_or(ERR, tl.where((real < 1) | (real > M), 2, 0))


@tr.jit
def refine_direct_ps(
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
    P: tl.constexpr,
    MP: tl.constexpr,
):
    pid = tl.program_id(0)
    p = pid % P
    t = pid // P
    raw = tl.load(COUNT)
    if pid == 0:
        qi = tl.arange(0, MP)
        tl.store(
            LEN + qi,
            tl.zeros([MP], tl.int32) + tl.minimum(tl.maximum(raw, 0), V),
            qi < M,
        )
    hi = t * BH + tl.arange(0, BH)
    if (raw > 0) & (raw <= V):
        count = raw
        hd = tl.make_tensor_descriptor(
            H, shape=[M, D], strides=[D, 1], block_shape=[BH, BD]
        )
        for group in tl.range(p, tl.cdiv(count, BR), P):
            rr = group * BR + tl.arange(0, BR)
            rows = tl.load(WORK + rr, rr < count, 0)
            rows = tl.minimum(rows, V - 1)
            acc = tl.zeros((BR, BH), tl.float32)
            for k in range(0, D, BD):
                ks = k + tl.arange(0, BD)
                w = tl.load(W + rows[:, None] * D + ks[None, :])
                h = hd.load([t * BH, k])
                acc = tl.dot(w, h.T, acc=acc)
            acc = acc.to(tl.bfloat16).to(tl.float32)
            ok = (rr < count)[:, None] & (hi < M)[None, :]
            pv = tl.load(PEN + (hi // N)[None, :] * PSTRIDE + rows[:, None], ok, 0.0)
            tl.store(SC + hi[None, :] * V + rr[:, None], acc + pv, ok)
    else:
        if (p == 0) & (t == 0):
            tl.atomic_or(ERR, 1)


@tr.jit
def refine_direct_ps_eok(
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
    P: tl.constexpr,
    MP: tl.constexpr,
):
    pid = tl.program_id(0)
    p = pid % P
    t = pid // P
    raw = tl.load(COUNT)
    if pid == 0:
        qi = tl.arange(0, MP)
        tl.store(
            LEN + qi,
            tl.zeros([MP], tl.int32) + tl.minimum(tl.maximum(raw, 0), V),
            qi < M,
        )
    hi = t * BH + tl.arange(0, BH)
    if (raw > 0) & (raw <= V):
        count = raw
        hd = tl.make_tensor_descriptor(
            H, shape=[M, D], strides=[D, 1], block_shape=[BH, BD]
        )
        for group in tl.range(p, tl.cdiv(count, BR), P):
            rr = group * BR + tl.arange(0, BR)
            rows = tl.load(WORK + rr, rr < count, 0)
            rows = tl.minimum(rows, V - 1)
            acc = tl.zeros((BR, BH), tl.float32)
            for k in range(0, D, BD):
                ks = k + tl.arange(0, BD)
                w = tl.load(W + rows[:, None] * D + ks[None, :])
                h = hd.load([t * BH, k])
                acc = tl.dot(w, h.T, acc=acc)
            acc = acc.to(tl.bfloat16).to(tl.float32)
            ok = (rr < count)[:, None] & (hi < M)[None, :]
            pv = tl.load(PEN + (hi // N)[None, :] * PSTRIDE + rows[:, None], ok, 0.0)
            tl.store(SC + hi[None, :] * V + rr[:, None], acc + pv, ok)
    else:
        if (p == 0) & (t == 0) & (raw != 0):
            tl.atomic_or(ERR, 1)
