import triton
import triton.language as tl

V_QWEN = 248320
K = 20
KSZ = 32
THREADS = 1024
PRIO_BITS = 18
PRIO_MAX = (1 << PRIO_BITS) - 1  # also the priority of any id outside [0, V)
I64MAX = 9223372036854775807


@triton.jit
def _ordered(v):
    b = v.to(tl.int32, bitcast=True).to(tl.int64) & 0xFFFFFFFF
    return tl.where(b >= 0x80000000, 0xFFFFFFFF - b, b + 0x80000000)


@triton.jit
def _unordered(o):
    b = tl.where(o >= 0x80000000, o - 0x80000000, 0xFFFFFFFF - o)
    return b.to(tl.uint32).to(tl.int32, bitcast=True).to(tl.float32, bitcast=True)


@triton.jit
def _priority(gid, V: tl.constexpr):
    """Filtered pivot priority (gid % 1024, gid // 1024); ids outside [0, V) get PRIO_MAX (after every valid id of equal value)."""
    ok = (gid >= 0) & (gid < V)
    g = tl.where(ok, gid, 0)
    return tl.where(ok, ((g % 1024) << 8) | (g // 1024), 262143)


@triton.jit
def merge_pairs_filtered(
    G,
    VALS,
    IDS,
    PROV,
    GSTRIDE,
    KSZ: tl.constexpr,
    NP: tl.constexpr,
    V: tl.constexpr,
    MARK: tl.constexpr,
    HAS_PROV: tl.constexpr,
):
    """Row q of the gathered int32 buffer (rank-major, slot, (value bits, global id); row pitch GSTRIDE int32): the KSZ largest of NP
    values in descending ToOrdered order, equal values by ascending filtered priority, then ascending gathered position; exact value
    bits and int64 ids. HAS_PROV: PROV[q] = 0 iff any raw lane id is MARK (all NP lanes, before pruning)."""
    q = tl.program_id(0)
    tl.static_assert(NP == 32 or NP == 64 or NP == 128)
    slot_bits: tl.constexpr = 5 if NP == 32 else (6 if NP == 64 else 7)
    slot_mask: tl.constexpr = NP - 1
    j = tl.arange(0, NP)
    base = G + q.to(tl.int64) * GSTRIDE
    vb = tl.load(base + 2 * j)  # int32 value bits
    gid = tl.load(base + 2 * j + 1)  # int32 global id
    v = vb.to(tl.float32, bitcast=True)
    o = _ordered(v)
    pr = _priority(gid.to(tl.int64), V)
    key = (
        (o << (18 + slot_bits)) | ((262143 - pr) << slot_bits) | (slot_mask - j)
    )  # descending sort: value, then smaller priority, then lower j
    ks = tl.sort(key, descending=True)
    slot = slot_mask - (ks & slot_mask)
    keep = j < KSZ
    vs = tl.load(base + 2 * slot).to(tl.float32, bitcast=True)
    ids = tl.load(base + 2 * slot + 1).to(tl.int64)
    tl.store(VALS + q * KSZ + j, vs, keep)
    tl.store(IDS + q * KSZ + j, ids, keep)
    if HAS_PROV:
        tl.store(PROV + q, (tl.max((gid == MARK).to(tl.int32), 0) == 0).to(tl.int32))


@triton.jit
def strict_extract20_filtered(
    VALS,
    IDS,
    OUTV,
    OUTI,
    CERT,
    OVF,
    FORCE,
    PROV,
    REAL,
    V: tl.constexpr,
    KSZ: tl.constexpr,
    K: tl.constexpr,
    PAD: tl.constexpr,
):
    """strict_extract20's certificate on slots already in filtered merge order: PROV[q] and no bad slot and pads form a suffix and
    >= K valid slots and (fewer than KSZ valid slots or value(slot K) strictly above value(slot KSZ)) and FORCE[q] == 0. Membership is
    the first K slots; the K stored slots are ordered by descending value then ascending global id. Uncertified live rows and rows >=
    REAL write the finite dummy (0.0 at slot 0, -inf elsewhere, id 0); OVF[q] = 1 - cover on live rows."""
    q = tl.program_id(0)
    s = tl.arange(0, KSZ)
    v = tl.load(VALS + q * KSZ + s)
    i = tl.load(IDS + q * KSZ + s).to(tl.int64)
    finite = (v == v) & (v < float("inf")) & (v > float("-inf"))
    inrange = (i >= 0) & (i < V)
    valid = finite & inrange
    if PAD:
        pad = v == float("-inf")
    else:
        pad = v != v
    bad = (
        (v != v)
        | (v == float("inf"))
        | (finite & (inrange == 0))
        | ((v == float("-inf")) & (pad == 0))
    )
    maxv = tl.max(tl.where(valid, s, -1), 0)
    minp = tl.min(tl.where(pad & (v == v), s, KSZ), 0)
    suffix = maxv < minp
    o = _ordered(v)
    nvalid = tl.sum(valid.to(tl.int32), 0)
    ok_k = tl.sum(
        tl.where(s == K - 1, o, 0), 0
    )  # merge order: slot K is the K-th largest
    ok_last = tl.sum(tl.where(s == KSZ - 1, o, 0), 0)
    cover = (nvalid < KSZ) | (ok_k > ok_last)
    ic = tl.where(valid, i, 0)
    key = tl.where(
        valid & (s < K), ((0xFFFFFFFF ^ o) << 18) | ic, 9223372036854775807
    )  # final order: value desc, then id asc
    srt = tl.sort(key)
    real = tl.load(REAL)
    live = q < real
    forced = tl.load(FORCE + q) != 0
    cert = (
        (tl.load(PROV + q) != 0)
        & (tl.sum(bad.to(tl.int32), 0) == 0)
        & suffix
        & (nvalid >= K)
        & cover
        & (forced == 0)
    )
    tl.store(CERT + q, tl.where(live, cert, True).to(tl.int32))
    tl.store(OVF + q, tl.where(live, cover == 0, False).to(tl.int32))
    ok = srt != 9223372036854775807
    idx = srt & 0x3FFFF
    val = _unordered(0xFFFFFFFF ^ (srt >> 18))
    keep = live & cert & ok
    dummy_v = tl.where(s == 0, 0.0, float("-inf"))
    tl.store(OUTV + q * K + s, tl.where(keep, val, dummy_v), s < K)
    tl.store(OUTI + q * K + s, tl.where(keep, idx, 0), s < K)
