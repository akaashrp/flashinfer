import math
import torch
import triton as tr
import triton.language as tl
from triton.language.extra.cuda import libdevice

from tiled import TiledHead, lower_reset_real, select_rows_real
from factored import G_HI, MARGIN, cached_row_factor, bank_fingerprint, _round_up_f32
import factored as F2

BOUND_GRID = (
    (32, 4),
    (16, 4),
    (64, 4),
    (32, 8),
    (16, 8),
    (64, 8),
)  # (QB, num_warps); first = C's configuration
S_LIMIT = 2.0**13  # W: s * 2^-133 <= 2^-120


@tr.jit
def encode_coarse_f(
    A, Q, META, D: tl.constexpr, X: tl.constexpr, GHI: tl.constexpr, MARG: tl.constexpr
):
    row = tl.program_id(0)
    k = tl.arange(0, X)
    a = tl.load(A + row * D + k, k < D, 0).to(tl.float32)
    mx = tl.max(tl.abs(a), 0)
    sc = tl.where(
        mx > 0, libdevice.exp2(libdevice.ceil(libdevice.log2(mx / 448.0))), 1.0
    )
    q = (a / sc).to(Q.dtype.element_ty)
    tl.store(Q + row * D + k, q, k < D)
    real = a.to(tl.float64)
    qf = q.to(tl.float32) * sc
    coarse = qf.to(tl.float64)
    tl.store(META + row * 8, sc)
    tl.store(
        META + row * 8 + 1,
        tl.sqrt(tl.sum(real * real, 0)).to(tl.float32) * 1.000001 + 1.0e-30,
    )
    er = real - coarse
    he32 = tl.sqrt(tl.sum(er * er, 0)).to(tl.float32) * 1.000001 + 1.0e-30
    tl.store(META + row * 8 + 2, he32)
    hq32 = tl.sqrt(tl.sum(coarse * coarse, 0)).to(tl.float32) * 1.000001 + 1.0e-30
    tl.store(META + row * 8 + 3, hq32)
    b64 = (he32.to(tl.float64) + GHI * hq32.to(tl.float64)) * MARG
    tl.store(META + row * 8 + 7, _round_up_f32(b64))


@tr.jit
def bound_from_acc16_s(
    ACC,
    WM,
    AF,
    HM,
    LO,
    UP,
    ROW,
    LOROW,
    REAL,
    V: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    BV: tl.constexpr,
    QB: tl.constexpr,
    SAVE: tl.constexpr,
):
    """factored16.bound_from_acc16_f with the residual column removed."""
    pv = tl.program_id(0)
    pq = tl.program_id(1)
    vi = pv * BV + tl.arange(0, BV)
    hi = pq * QB + tl.arange(0, QB)
    mv = vi < V
    mq = hi < M
    ah = tl.load(
        ACC + vi[:, None] * N + hi[None, :], mv[:, None] & mq[None, :], 0.0
    ).to(tl.float32)
    ws = tl.load(WM + vi * 4, vi < V, 1.0)
    wc = tl.load(WM + vi * 4 + 3, vi < V, 0.0)
    af = tl.load(AF + vi, vi < V, 0.0)
    hs = tl.load(HM + hi * 8, hi < M, 1.0)
    hn = tl.load(HM + hi * 8 + 1, hi < M, 0.0)
    bq = tl.load(HM + hi * 8 + 7, hi < M, 0.0)
    th = ah * ws[:, None] * hs[None, :]
    c = th
    error = (
        af[:, None] * hn[None, :] + wc[:, None] * bq[None, :] + 1.0e-6 * tl.abs(c)
    ) * 1.00001 + 1.0e-25
    rel: tl.constexpr = 2.0**-8 / (1.0 - 2.0**-8)
    ab: tl.constexpr = 2.0**-120
    store = rel * tl.abs(th) * 1.00001 + ab
    error = error + store
    lo = (c - error).to(tl.bfloat16).to(tl.float32)
    up = (c + error).to(tl.bfloat16).to(tl.float32)
    real = tl.load(REAL)
    ok = (vi < V)[:, None] & (hi < real)[None, :]
    lo = tl.where(ok, lo, -float("inf"))
    up = tl.where(ok, up, -float("inf"))
    tl.store(LO + pv * M + hi, tl.max(lo, 0), hi < M)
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


@tr.jit
def query_norm(A, HM, D: tl.constexpr, X: tl.constexpr):
    """hn as the encoder's META 1: FP64 sum of squares, sqrt, FP32, outward margin."""
    row = tl.program_id(0)
    k = tl.arange(0, X)
    a = tl.load(A + row * D + k, k < D, 0).to(tl.float32)
    real = a.to(tl.float64)
    tl.store(
        HM + row * 4,
        tl.sqrt(tl.sum(real * real, 0)).to(tl.float32) * 1.000001 + 1.0e-30,
    )


@tr.jit
def bound_w16(
    Y,
    WM,
    AF,
    HM,
    LO,
    UP,
    ROW,
    LOROW,
    REAL,
    V: tl.constexpr,
    M: tl.constexpr,
    BV: tl.constexpr,
    QB: tl.constexpr,
    SAVE: tl.constexpr,
):
    """W certificate on the physical [M, V] BF16 output; C's endpoint, mask, tile-maximum and ROW [V, M] conventions."""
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
    tl.store(LO + pv * M + hi, tl.max(lo, 0), hi < M)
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


def w_row_factor(wm):
    wn = wm[:, 1].double()
    we = wm[:, 2].double()
    wc = wm[:, 3].double()
    a64 = (we + G_HI * (wc + wn)) * MARGIN
    a32 = a64.float()
    a32 = torch.where(
        a32.double() < a64, torch.nextafter(a32, torch.full_like(a32, math.inf)), a32
    )
    if not bool(torch.isfinite(a32).all()) or not bool((a32.double() >= a64).all()):
        raise ValueError("W row factor construction failed its outward check")
    return a32.contiguous()


def w_fingerprint(qw, wm):
    return tuple(
        (
            int(t.data_ptr()),
            int(t.storage_offset()),
            tuple(t.shape),
            int(t._version),
            str(t.device),
        )
        for t in (qw, wm)
    )


class S16Head(TiledHead):
    """Matched single-coarse FP8 head: LibHead16's buffers and provider call at N = round16(M); single-level bound."""

    def __init__(self, bank, w, m, *, real, qb=32, warps=4):
        F2.require_supported_d(
            w.shape[1]
        )  # D = 4096, or 3840 with gemma_c_adapter's guard installed
        TiledHead.__init__(self, bank, w, m, "res", real=real, qt=32)
        self.cert = "s16f"
        self.n = ((m + 15) // 16) * 16
        self.q = torch.zeros(
            (self.n, self.d), device=w.device, dtype=torch.float8_e4m3fn
        )
        self.hmeta = torch.zeros((m, 8), device=w.device, dtype=torch.float32)
        self.one = torch.ones((), device=w.device, dtype=torch.float32)
        self.acc = torch.empty((self.v, self.n), device=w.device, dtype=torch.bfloat16)
        self.af, self.bank_fp = cached_row_factor(
            bank
        )  # lib16f's A_v, the same tensor for the same bank
        if self.af.numel() != self.v:
            raise ValueError("row factor does not match the bank")
        self.qb, self.warps = qb, warps

    def check_binding(self):
        if bank_fingerprint(self.bank) != self.bank_fp:
            raise ValueError(
                "bank metadata binding changed after head construction; rebuild the head and graphs"
            )

    def storage_bytes(self):
        e = lambda t: t.numel() * t.element_size()
        return dict(
            bf16_accumulator=e(self.acc),
            row_bf16=e(self.row),
            query_fp8=e(self.q),
            query_meta=e(self.hmeta),
            tile_endpoints=e(self.lo) + e(self.up),
            worklist=e(self.rows),
            reduction=e(self.max) + e(self.idx),
            row_factor_shared_per_bank=self.af.numel() * 4,
        )

    def screening(self, h, save=False):
        m, d = self.m, self.d
        if not torch.cuda.is_current_stream_capturing():
            self.check_binding()
        if save and self.lorow is None:
            self.lorow = torch.empty((self.v, m), device=h.device, dtype=torch.float32)
        lorow = self.lorow if save else self.row
        self.kernels["encode"] = encode_coarse_f[(m,)](
            h,
            self.q,
            self.hmeta,
            d,
            tr.next_power_of_2(d),
            G_HI,
            MARGIN,
            num_warps=4,
            enable_fp_fusion=False,
        )
        torch._scaled_mm(
            self.bank.q,
            self.q.t(),
            self.one,
            self.one,
            out_dtype=torch.bfloat16,
            use_fast_accum=False,
            out=self.acc,
        )
        self.kernels["bound"] = bound_from_acc16_s[(self.nv, tr.cdiv(m, self.qb))](
            self.acc,
            self.wmeta,
            self.af,
            self.hmeta,
            self.lo,
            self.up,
            self.row,
            lorow,
            self.real,
            self.v,
            m,
            self.n,
            self.bv,
            self.qb,
            save,
            num_warps=self.warps,
            enable_fp_fusion=False,
        )
        self.kernels["lower"] = lower_reset_real[(m,)](
            self.lo,
            self.best,
            self.count,
            self.err,
            self.real,
            m,
            self.nv,
            tr.next_power_of_2(self.nv),
            num_warps=4,
        )
        self.kernels["select"] = select_rows_real[(tr.cdiv(self.v, 256),)](
            self.row,
            self.best,
            self.rows,
            self.count,
            self.real,
            self.v,
            m,
            256,
            32,
            tr.cdiv(m, 32),
            num_warps=4,
        )


class SelectiveScratch:
    def __init__(self, max_m, v, device, label):
        if int(max_m) <= 0 or int(v) <= 0:
            raise ValueError(f"SelectiveScratch: shape [{max_m}, {v}]")
        self.max_m, self.v, self.label = int(max_m), int(v), str(label)
        n = self.max_m * self.v
        self.y_buf = torch.empty(n, device=device, dtype=torch.bfloat16)
        self.row_buf = torch.empty(n, device=device, dtype=torch.bfloat16)
        self.sc_buf = torch.empty(n, device=device, dtype=torch.float32)

    def _fit(self, m, v, device):
        if (
            v != self.v
            or not 0 < m <= self.max_m
            or self.y_buf.device != torch.device(device)
        ):
            raise ValueError(
                f"SelectiveScratch {self.label!r} [{self.max_m}, {self.v}] on {self.y_buf.device} cannot serve [{m}, {v}] on {device}"
            )

    def y(self, m, v, device):
        self._fit(m, v, device)
        return self.y_buf[: m * v].view(m, v)

    def row_buffer(self, m, v, device):
        self._fit(m, v, device)
        return self.row_buf[: m * v]

    def sc(self, m, v, device):
        self._fit(m, v, device)
        return self.sc_buf[: m * v].view(m, v)


class W16Head(TiledHead):
    """Complete weight-only head. `bank8` = (qw int8 [V, D], wm FP32 [V, 4]); `af8` = w_row_factor(wm), built once per
    bank8 by the caller; `producer` = a WProducer bound to this head's output buffer."""

    def __init__(
        self, bank8, af8, w, m, *, real, producer_factory, qb=32, warps=4, scratch=None
    ):
        from types import SimpleNamespace

        qw, wm = bank8
        if (
            tuple(qw.shape) != tuple(w.shape)
            or qw.dtype != torch.int8
            or wm.shape != (w.shape[0], 4)
        ):
            raise ValueError("int8 bank does not match the weight")
        if af8.numel() != w.shape[0] or af8.dtype != torch.float32:
            raise ValueError("W row factor does not match the bank")
        if scratch is not None and type(scratch) is not SelectiveScratch:
            raise TypeError(
                f"scratch must be a heads_cs.SelectiveScratch, not {type(scratch).__name__}"
            )
        TiledHead.__init__(
            self,
            SimpleNamespace(q=qw, meta=wm),
            w,
            m,
            "row",
            real=real,
            row_buffer=None
            if scratch is None
            else scratch.row_buffer(m, w.shape[0], w.device),
        )
        self.selective_scratch = scratch
        self.cert = "w16"
        self.q = None
        self.af = af8
        self.bank_fp = w_fingerprint(qw, wm)
        self.hmeta = torch.zeros((m, 4), device=w.device, dtype=torch.float32)
        self.y = (
            torch.empty((m, self.v), device=w.device, dtype=torch.bfloat16)
            if scratch is None
            else scratch.y(m, self.v, w.device)
        )
        self.producer = producer_factory(qw, self.y)
        self.qb, self.warps = qb, warps

    def check_binding(self):
        if w_fingerprint(self.qw, self.wmeta) != self.bank_fp:
            raise ValueError(
                "int8 bank binding changed after head construction; rebuild the head and graphs"
            )

    def storage_bytes(self):
        e = lambda t: t.numel() * t.element_size()
        return dict(
            bf16_output=e(self.y),
            row_bf16=e(self.row),
            query_meta=e(self.hmeta),
            tile_endpoints=e(self.lo) + e(self.up),
            worklist=e(self.rows),
            reduction=e(self.max) + e(self.idx),
            row_factor_shared_per_bank=self.af.numel() * 4,
        )

    def screening(self, h, save=False):
        m, d = self.m, self.d
        if not torch.cuda.is_current_stream_capturing():
            self.check_binding()
        if save and self.lorow is None:
            self.lorow = torch.empty((self.v, m), device=h.device, dtype=torch.float32)
        lorow = self.lorow if save else self.row
        self.kernels["norm"] = query_norm[(m,)](
            h, self.hmeta, d, tr.next_power_of_2(d), num_warps=4, enable_fp_fusion=False
        )
        self.producer(h)
        self.kernels["bound"] = bound_w16[(self.nv, tr.cdiv(m, self.qb))](
            self.y,
            self.wmeta,
            self.af,
            self.hmeta,
            self.lo,
            self.up,
            self.row,
            lorow,
            self.real,
            self.v,
            m,
            self.bv,
            self.qb,
            save,
            num_warps=self.warps,
            enable_fp_fusion=False,
        )
        self.kernels["lower"] = lower_reset_real[(m,)](
            self.lo,
            self.best,
            self.count,
            self.err,
            self.real,
            m,
            self.nv,
            tr.next_power_of_2(self.nv),
            num_warps=4,
        )
        self.kernels["select"] = select_rows_real[(tr.cdiv(self.v, 256),)](
            self.row,
            self.best,
            self.rows,
            self.count,
            self.real,
            self.v,
            m,
            256,
            32,
            tr.cdiv(m, 32),
            num_warps=4,
        )


class WProducer:
    def __init__(self, mig, cutlass, cute, fd, cfg, qw, out, m):
        import run_w8 as W8
        import w8_kernel as WK
        import cuda.bindings.driver as cuda

        self.cuda, self.W8, self.fd = cuda, W8, fd
        self.qw, self.out, self.m = qw, out, m
        V, K = qw.shape
        if not WK.can_implement(mig, cutlass, cfg, V, m, K):
            raise ValueError(
                f"configuration {WK.cfg_name(cfg)} cannot implement V={V} M={m} K={K}"
            )
        h0 = torch.zeros((m, K), device=qw.device, dtype=torch.bfloat16)
        (ca, cb, cc), self.layouts = W8.w_operands(qw, h0, out, fd, mig)
        nc = cfg["cluster_shape_mn"][0] * cfg["cluster_shape_mn"][1]
        import cutlass.utils as CU

        self.max_clusters = CU.HardwareInfo().get_max_active_clusters(nc)
        k = WK.make_kernel(mig, cutlass, cfg)
        self.fn = cute.compile(
            k,
            ca,
            None,
            cb,
            cc,
            self.max_clusters,
            cuda.CUstream(torch.cuda.current_stream().cuda_stream),
        )
        self.mig = mig
        self.name = WK.cfg_name(cfg)
        self.views = {}

    def views_for(self, h):
        key = (int(h.data_ptr()), tuple(h.shape), tuple(h.stride()))
        v = self.views.get(key)
        if v is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "W producer views for a new hidden tensor cannot be built during graph capture"
                )
            if (
                h.dtype != torch.bfloat16
                or tuple(h.shape) != (self.m, self.qw.shape[1])
                or not h.is_contiguous()
            ):
                raise ValueError("hidden must be contiguous BF16 [M, K]")
            v = self.W8.w_operands(self.qw, h, self.out, self.fd, self.mig)[0]
            self.views[key] = v
        return v

    def __call__(self, h):
        ca, cb, cc = self.views_for(h)
        self.fn(
            ca,
            None,
            cb,
            cc,
            self.cuda.CUstream(torch.cuda.current_stream().cuda_stream),
        )
