import torch
import triton
import triton.language as tl

import strict_k20 as SK

V, CHUNK, K, KSZ = SK.V_QWEN, SK.CHUNK, SK.K, SK.KSZ
MARK = (
    -2147483647
)  # reserved raw-packet id: no valid id, no li + LO sentinel (|li| <= KS)


@triton.jit
def pack_pairs_own_mark(
    VALS,
    IDS,
    OUT,
    LO,
    VSTRIDE,
    ISTRIDE,
    ERR0,
    ERR1,
    KSZ: tl.constexpr,
    RANK,
    WORLD: tl.constexpr,
    CYC: tl.constexpr,
    MARK: tl.constexpr,
):
    q = tl.program_id(0)
    s = tl.arange(0, KSZ)
    v = tl.load(VALS + q * VSTRIDE + s).to(tl.int32, bitcast=True)
    li = tl.load(IDS + q * ISTRIDE + s)
    if CYC:
        gi = tl.where(li >= 0, ((li // 128) * WORLD + RANK) * 128 + li % 128, li + LO)
    else:
        gi = li + LO
    bad = (tl.load(ERR0) != 0) | (tl.load(ERR1) != 0)
    mark = bad & (s == 0)
    v = tl.where(mark, -8388608, v)  # 0xFF800000 (-inf) as int32
    gi = tl.where(mark, MARK, gi)
    tl.store(OUT + q * (2 * KSZ) + 2 * s, v)
    tl.store(OUT + q * (2 * KSZ) + 2 * s + 1, gi.to(tl.int32))


@triton.jit
def raw_lane_prov(G, GSTRIDE, PROV, NP: tl.constexpr, MARK: tl.constexpr):
    """Row q of the gathered int32 packet (rank-major lanes, (value, id) pairs): PROV[q] = 0 iff any lane carries MARK."""
    q = tl.program_id(0)
    j = tl.arange(0, NP)
    ids = tl.load(G + q * GSTRIDE + 2 * j + 1)
    tl.store(PROV + q, (tl.max((ids == MARK).to(tl.int32), 0) == 0).to(tl.int32))


@triton.jit
def need_dense(CERT, REAL, NEED, FIX, M: tl.constexpr, MP: tl.constexpr):
    r = tl.arange(0, MP)
    real = tl.load(REAL)
    c = tl.load(CERT + r, r < M, 1)
    bad = (r < real) & (c == 0)
    tl.store(FIX + r, 0, r < M)
    tl.store(NEED, tl.max(bad.to(tl.int32), 0) > 0)


@triton.jit
def dense_commit(
    DV, DI, OUTV, OUTI, CERT, REAL, FIX, K: tl.constexpr, KP: tl.constexpr
):
    """Copy the dense radix row (DV FP32 / DI int64 [M, K]) into the slots only for a live uncertified row; FIX[q] records it."""
    q = tl.program_id(0)
    j = tl.arange(0, KP)
    fix = (q < tl.load(REAL)) & (tl.load(CERT + q) == 0)
    m = (j < K) & fix
    tl.store(OUTV + q * K + j, tl.load(DV + q * K + j, j < K, 0.0), m)
    tl.store(OUTI + q * K + j, tl.load(DI + q * K + j, j < K, 0), m)
    tl.store(FIX + q, fix.to(tl.int32))


def _ext_prep_src(g, p, t):
    return (g.float() + p) / t


def cyc_to_global(g, m, world, vsh):
    """Gathered BF16 [m, world * vsh] (rank-major cyc128 lanes) -> [m, V] in global token order: global block j * world + r."""
    return g.view(m, world, vsh // 128, 128).transpose(1, 2).reshape(m, world * vsh)


class DenseNative:
    """ExtServe's dense binding at one M instance. `gather` is that instance's MultimemAllGatherer (BF16 [m, vsh] per rank),
    `prep` the compiled _ext_prep_src (ExtServe's ext_prep) and `topk` flashinfer.topk.top_k."""

    def __init__(self, m, world, vsh, gather, prep, topk):
        self.m, self.world, self.vsh, self.gather, self.prep, self.topk = (
            m,
            world,
            vsh,
            gather,
            prep,
            topk,
        )

    def __call__(self, y, pen_src, temp):
        g = self.gather(y)
        if (
            tuple(g.shape) != (self.m, self.world * self.vsh)
            or g.dtype != torch.bfloat16
        ):
            raise ValueError(f"dense gather layout {tuple(g.shape)} {g.dtype}")
        z = self.prep(cyc_to_global(g, self.m, self.world, self.vsh), pen_src, temp)
        return self.topk(z, K, sorted=True, deterministic=True)


class NativeTail:
    """extract -> need -> IF(dense) -> one shared native draw, for one head instance at physical M."""

    def __init__(self, m, dense, run_if, device):
        self.m, self.dense, self.run_if = m, dense, run_if
        z = lambda *s, dt: torch.zeros(s, device=device, dtype=dt)
        self.v20, self.i20 = z(m, K, dt=torch.float32), z(m, K, dt=torch.int64)
        self.cert, self.ovf, self.fix, self.force = (
            z(m, dt=torch.int32) for _ in range(4)
        )
        self.prov = torch.ones(m, device=device, dtype=torch.int32)
        self.need = torch.zeros((), device=device, dtype=torch.bool)
        self.mp = 1 << (m - 1).bit_length()
        self.dense_calls = z(1, dt=torch.int64)

    def authenticate(self, g_raw):
        """P5: both raw rank lanes, before merge_pairs. g_raw is the gathered int32 packet [m, world * 2 * KSZ]."""
        raw_lane_prov[(self.m,)](
            g_raw, g_raw.stride(0), self.prov, g_raw.shape[1] // 2, MARK, num_warps=1
        )

    def dense_body(self, y, pen_src, temp, real, gemm):
        if gemm is not None:
            gemm()
        dv, di = self.dense(y, pen_src, temp)
        dense_commit[(self.m,)](
            dv, di, self.v20, self.i20, self.cert, real, self.fix, K, 32, num_warps=1
        )
        self.dense_calls.add_(1)

    def __call__(
        self, mv, mi, real, y, pen_src, temp, gemm, sampling, seed, offset, out_tok=None
    ):
        SK.strict_extract20[(self.m,)](
            mv,
            mi,
            self.v20,
            self.i20,
            self.cert,
            self.ovf,
            self.force,
            self.prov,
            real,
            V,
            KSZ,
            K,
            CHUNK,
            True,
            num_warps=1,
        )
        need_dense[(1,)](
            self.cert, real, self.need, self.fix, self.m, self.mp, num_warps=1
        )
        self.run_if(self.need, lambda: self.dense_body(y, pen_src, temp, real, gemm))
        if sampling is None:  # CPU fixture: slots only, no FlashInfer draw
            return None
        return SK.native_compact_sample(
            torch, sampling, self.v20, self.i20, seed, offset, 0.95, out_tok
        )
