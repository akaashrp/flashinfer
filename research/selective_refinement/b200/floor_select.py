import torch
import triton as tr
import triton.language as tl

KS = 32
CAP = 256
BLK = 1024


@tr.jit
def _key(z, col):
    b = (
        z.to(tl.int32, bitcast=True).to(tl.int64) & 0xFFFFFFFF
    )  # IEEE bits as uint32 in int64
    ordv = tl.where(
        b >= 0x80000000, 0xFFFFFFFF - b, b + 0x80000000
    )  # monotone in the float value (-inf lowest)
    return ((ordv - 0x80000000) << 32) + (
        0xFFFFFFFF - col.to(tl.int64)
    )  # signed high part; low = 2^32-1 - column


@tr.jit
def _first_ks(sorted_keys, N: tl.constexpr, KS: tl.constexpr):
    k2 = tl.reshape(
        sorted_keys, [N // KS, KS]
    )  # row 0 = the first KS keys of a descending sort
    r = tl.arange(0, N // KS)[:, None]
    return tl.sum(tl.where(r == 0, k2, 0), 0)


@tr.jit
def floor_select_k(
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
    r0 = tl.minimum(tl.maximum(tl.load(ROWS), 0), VMAX).to(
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
    rid = tl.load(ROWS + tl.where(valid, col, 0), valid, 0)
    rid = tl.where(valid, tl.minimum(tl.maximum(rid, 0), VMAX).to(tl.int64), r0)
    tl.store(VALS + q * KS + j, tl.where(valid, val, float("-inf")))
    tl.store(IDS + q * KS + j, rid)


class FloorSelect:
    def __init__(self, m, device):
        self.m = m
        self.wsv = torch.empty(m * CAP, device=device, dtype=torch.float32)
        self.wsi = torch.empty(m * CAP, device=device, dtype=torch.int32)
        self.ovf = torch.zeros(m, device=device, dtype=torch.int32)

    def __call__(self, sc, lengths, best, real, rows, v, vals, ids):
        """sc [M, >=V] FP32 (row stride LDS), lengths [M] int32, best [M] FP32 post-exchange, real [] int32, rows [>=1] int32 local
        union, v = local shard size. Writes vals [M, KS] FP32 and ids [M, KS] int64 (contiguous) and returns them."""
        floor_select_k[(self.m,)](
            sc,
            sc.stride(0),
            lengths,
            best,
            real,
            rows,
            self.wsv,
            self.wsi,
            vals,
            ids,
            self.ovf,
            v - 1,
            sc.shape[1],
            KS=KS,
            CAP=CAP,
            BLK=BLK,
            num_warps=4,
        )
        return vals, ids
