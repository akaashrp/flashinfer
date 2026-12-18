import triton
import triton.language as tl

V_QWEN = 248320
CHUNK = 49664
BLOCK_THREADS = 1024
K = 20
KSZ = 32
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
def strict_extract20(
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
    CHUNK: tl.constexpr,
    PAD: tl.constexpr,
):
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
    ic = tl.where(valid, i, 0)
    cta = ic // CHUNK
    pos = ic - cta * CHUNK
    rank = (cta << 16) | ((pos % 1024) << 6) | (pos // 1024)
    key = tl.where(
        valid, ((0xFFFFFFFF ^ _ordered(v)) << 19) | rank, 9223372036854775807
    )
    srt = tl.sort(key)  # ascending: native order, invalid / padding last
    nvalid = tl.sum(valid.to(tl.int32), 0)
    kk = tl.sum(tl.where(s == K - 1, srt, 0), 0)
    klast = tl.sum(tl.where(s == KSZ - 1, srt, 0), 0)
    cover = (nvalid < KSZ) | (
        (kk >> 19) < (klast >> 19)
    )  # value(slot 20) strictly above value(slot 32)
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
    r = srt & 0x7FFFF
    idx = (r >> 16) * CHUNK + (r & 0x3F) * 1024 + ((r >> 6) & 0x3FF)
    val = _unordered(0xFFFFFFFF ^ (srt >> 19))
    keep = live & cert & ok
    dummy_v = tl.where(s == 0, 0.0, float("-inf"))
    tl.store(
        OUTV + q * K + s, tl.where(keep, val, dummy_v), s < K
    )  # exactly K = 20 stored scores
    tl.store(OUTI + q * K + s, tl.where(keep, idx, 0), s < K)


def native_compact_sample(
    torch, sampling, v20, i20, seed, offset, top_p=0.95, out_tok=None
):
    """The shared native compact sample on all M physical rows, identical to sampling._top_k_first_fast_path after its top_k
    (from_logits: values.float(), torch.softmax over the 20 ordered values; top_p_sampling_from_probs(deterministic=True) with
    ExtServe's scalar card top_p and its TP-common device seed / offset tensors; gather of the slot id). The Philox stream of row q is
    curand_init(seed, q, offset), so the same physical row index, seed and offset reproduce ExtServe's draw."""
    probs = torch.softmax(v20.float(), dim=-1)
    local = sampling.top_p_sampling_from_probs(
        probs, top_p, None, True, check_nan=False, seed=seed, offset=offset
    )
    tok = i20.gather(1, local.view(-1, 1).long()).squeeze(1)
    if out_tok is not None:
        out_tok.copy_(tok)
        return out_tok
    return tok.to(torch.int32)
