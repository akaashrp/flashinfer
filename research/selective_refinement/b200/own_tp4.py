import hashlib

import torch
import triton as tr
import triton.language as tl

BLK = 128
LAYOUTS = ("contig", "cyc128")
CERTS = ("max20", "quota5")


def owned_rows(V, world, rank, layout, device=None):
    """Global ids of the rank's local rows, int64 [V / world], in local order."""
    if layout not in LAYOUTS or V % (BLK * world) or not 0 <= rank < world:
        raise ValueError(f"ownership {layout} V {V} world {world} rank {rank}")
    per = V // world
    l = torch.arange(per, dtype=torch.int64, device=device)
    if layout == "contig":
        return l + rank * per
    return BLK * (world * (l // BLK) + rank) + l % BLK


def owner_of(ids, V, world, layout):
    """Owning rank of global ids (any integer tensor), same device."""
    if layout == "contig":
        return torch.div(ids, V // world, rounding_mode="floor")
    return torch.remainder(torch.div(ids, BLK, rounding_mode="floor"), world)


def rows_digest(idx):
    return hashlib.sha256(
        idx.detach().to("cpu", torch.int64).contiguous().numpy().tobytes()
    ).hexdigest()


def cert_params(cert, K, world):
    """(witness rank k, MIN reduction) for a certificate at target K."""
    if cert == "max20":
        return K, False
    if cert == "quota5":
        if K % world:
            raise ValueError(f"quota: target K {K} is not divisible by world {world}")
        return K // world, True
    raise ValueError(f"certificate {cert}")


@tr.jit
def pack_pairs_own(
    VALS,
    IDS,
    OUT,
    LO,
    VSTRIDE,
    ISTRIDE,
    KSZ: tl.constexpr,
    RANK,
    WORLD: tl.constexpr,
    CYC: tl.constexpr,
):
    """Row q: OUT[q, 2s] = bits(VALS[q, s]), OUT[q, 2s + 1] = int32(global id of IDS[q, s]); global id = g_RANK(id) for id >= 0 when CYC,
    else id + LO (tail_fused.pack_pairs)."""
    q = tl.program_id(0)
    s = tl.arange(0, KSZ)
    v = tl.load(VALS + q * VSTRIDE + s).to(tl.int32, bitcast=True)
    li = tl.load(IDS + q * ISTRIDE + s)
    if CYC:
        gi = tl.where(li >= 0, ((li // 128) * WORLD + RANK) * 128 + li % 128, li + LO)
    else:
        gi = li + LO
    i = gi.to(tl.int32)
    tl.store(OUT + q * (2 * KSZ) + 2 * s, v)
    tl.store(OUT + q * (2 * KSZ) + 2 * s + 1, i)


@tr.jit
def select_rows_real_xred(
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
    RED_MIN: tl.constexpr,
):
    """select_rows_real_xmax with BEST[q] = min (RED_MIN) or max over ranks of the gathered lane-0 FP32 witnesses, NaN-propagating."""
    vi = tl.program_id(0) * R + tl.arange(0, R)
    real = tl.load(REAL)
    hits = tl.zeros((R,), tl.int32)
    for q in tl.static_range(NQ):
        hi = q * QC + tl.arange(0, QC)
        up = tl.load(
            UP + vi[:, None] * M + hi[None, :],
            (vi < V)[:, None] & (hi < M)[None, :],
            -float("inf"),
        ).to(tl.float32)
        best = tl.load(G + hi * GS, hi < M, float("inf"))
        for w in tl.static_range(1, WORLD):
            if RED_MIN:
                best = tl.minimum(
                    best,
                    tl.load(G + hi * GS + w * 4, hi < M, float("inf")),
                    propagate_nan=tl.PropagateNan.ALL,
                )
            else:
                best = tl.maximum(
                    best,
                    tl.load(G + hi * GS + w * 4, hi < M, float("inf")),
                    propagate_nan=tl.PropagateNan.ALL,
                )
        if tl.program_id(0) == 0:
            tl.store(BEST + hi, best, hi < M)
        best = tl.where(hi < real, best, float("inf"))
        hits += tl.sum((up >= best[None, :]).to(tl.int32), 1)
    keep = (hits > 0) & (vi < V)
    local = tl.cumsum(keep.to(tl.int32), 0) - 1
    n = tl.sum(keep.to(tl.int32), 0)
    base = tl.atomic_add(COUNT, n, sem="relaxed")
    tl.store(WORK + base + local, vi, keep)


@tr.jit
def select_rows_tiles_xred(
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
    RED_MIN: tl.constexpr,
):
    """gt_kernels.select_rows_tiles_xmax with the RED_MIN reduction of select_rows_real_xred."""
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
            if RED_MIN:
                best = tl.minimum(
                    best,
                    tl.load(G + hi * GS + w * 4, hi < M, float("inf")),
                    propagate_nan=tl.PropagateNan.ALL,
                )
            else:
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


PUB_BLOCK = 4096  # owned columns per program (pub_fused.BLOCK)


@tr.jit(do_not_specialize=["key_base"])
def _publish_owned(
    SRC,
    DST,
    TS,
    TD,
    KS,
    KD,
    PS,
    PD,
    REAL,
    KEYS,
    GUARD,
    key_base,
    r,
    PER,
    LO,
    RANK,
    s_stride,
    d_stride,
    t_stride,
    WORLD: tl.constexpr,
    CYC: tl.constexpr,
    BLOCK: tl.constexpr,
    KEYED: tl.constexpr,
):
    row = tl.program_id(0)
    blk = tl.program_id(1)
    offs = blk * BLOCK + tl.arange(0, BLOCK)
    m = offs < PER
    if CYC:
        col = ((offs // 128) * WORLD + RANK) * 128 + offs % 128
    else:
        col = offs + LO
    tl.store(
        DST + row * d_stride + offs, tl.load(SRC + row * s_stride + col, mask=m), mask=m
    )
    if blk == 0:
        tl.store(TD + row * t_stride, tl.load(TS + row * t_stride))
        tl.store(KD + row, tl.load(KS + row))
        tl.store(PD + row, tl.load(PS + row))
        if KEYED:
            tl.store(KEYS + row, key_base.to(tl.int64) + row)
        if row == 0:
            tl.store(REAL, r)
            if KEYED:
                tl.store(GUARD, 1)


def publish_owned(
    src,
    dst,
    temp_src,
    temp,
    tks_src,
    tks,
    tps_src,
    tps,
    real,
    r,
    rank,
    world,
    layout,
    *,
    keys=None,
    guard=None,
    key_base=None,
):
    """pub_fused.publish_dense restricted to the rank's owned columns: dst [M, V / world] receives src[:r, owned_rows] plus the cards."""
    import pub_fused as PF

    PF._check(src, dst, temp_src, temp, tks_src, tks, tps_src, tps, real, r)
    v = src.shape[1]
    per = v // world
    assert dst.shape[1] == per and v % (BLK * world) == 0 and layout in LAYOUTS
    keyed = key_base is not None
    if keyed and (keys is None or guard is None or not 0 <= key_base <= (1 << 63) - r):
        raise ValueError("invalid advancing-key publication")
    _publish_owned[(r, tr.cdiv(per, PUB_BLOCK))](
        src,
        dst,
        temp_src,
        temp,
        tks_src,
        tks,
        tps_src,
        tps,
        real,
        keys,
        guard,
        key_base if keyed else 0,
        r,
        per,
        rank * per,
        rank,
        src.stride(0),
        dst.stride(0),
        temp.stride(0),
        WORLD=world,
        CYC=layout == "cyc128",
        BLOCK=PUB_BLOCK,
        KEYED=keyed,
        num_warps=8,
    )


def cert_census(a1p, rr, world, K, gather_obj):
    """Untimed, eager, after a replay of the T graph: the per-query thresholds of max20 / quota5 / g20 from every rank's witness row
    (thr_in [M, nvp], the cutoff kernel's exact input, -inf padded) and this rank's union under each, by the select predicate
    (rows with BF16 upper >= T for some real query). Returns this rank's record; gather_obj is the CPU-group object all-gather."""
    b = a1p.wj.b
    thr = a1p.wj.thr_in[:rr].float()
    top = torch.topk(thr, K, dim=1).values  # sorted, with multiplicity
    allw = torch.tensor(
        gather_obj(top.cpu().tolist()), dtype=torch.float32, device=thr.device
    )  # [world, rr, K]
    kq = K // world
    t = dict(
        max20=allw[:, :, K - 1].amax(0),
        quota5=allw[:, :, kq - 1].amin(0),
        g20=torch.topk(allw.permute(1, 0, 2).reshape(rr, world * K), K, dim=1).values[
            :, K - 1
        ],
    )
    up = b.row[:, :rr].float()
    union = {n: int((up >= tv[None, :]).any(1).sum()) for n, tv in t.items()}
    best = b.best[:rr].float()
    return dict(
        union=union,
        thresholds={n: tv.cpu().tolist() for n, tv in t.items()},
        kernel_count=int(b.count.flatten()[0]),
        best_equal={n: bool((tv == best).all()) for n, tv in t.items()},
    )
