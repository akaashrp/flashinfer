import math
import weakref
import torch
import triton as tr
import triton.language as tl
from triton.language.extra.cuda import libdevice

from libhead import LibHead
from tiled import lower_reset_real, select_rows_real

SUPPORTED_D = 4096
G_HI = math.nextafter(
    1.0 / 1023.0, math.inf
)  # >= gamma(4D) for D = 4096 only (4Du = 2^-10 exactly)
MARGIN = 1.0 + 2.0**-50


def require_supported_d(d):
    if int(d) != SUPPORTED_D:
        raise ValueError(
            f"factored certificate constants are for D = {SUPPORTED_D}; got D = {d}"
        )


def row_factor(meta):
    """A_v = RU32((we + G_HI*wn) * MARGIN) from the bank's FP32 metadata (V, 4: ws, wn, we, wc); FP64 on device."""
    wn = meta[:, 1].double()
    we = meta[:, 2].double()
    a64 = (we + G_HI * wn) * MARGIN
    a32 = a64.float()
    a32 = torch.where(
        a32.double() < a64, torch.nextafter(a32, torch.full_like(a32, math.inf)), a32
    )
    if not bool(torch.isfinite(a32).all()) or not bool((a32.double() >= a64).all()):
        raise ValueError("row factor construction failed its outward check")
    return a32.contiguous()


_ROW_FACTORS = (
    weakref.WeakKeyDictionary()
)  # bank object -> (binding fingerprint, factor); dies with the bank


def bank_fingerprint(bank):
    m = bank.meta
    return (
        str(getattr(bank, "generation", None)),
        tuple(getattr(bank, "shape", ())),
        int(m.data_ptr()),
        int(m.storage_offset()),
        tuple(m.shape),
        int(m._version),
        str(m.device),
    )


def cached_row_factor(bank):
    fp = bank_fingerprint(bank)
    hit = _ROW_FACTORS.get(bank)
    if (
        hit is None or hit[0] != fp
    ):  # first use, or the binding changed: invalidate and rebuild
        hit = (fp, row_factor(bank.meta))
        _ROW_FACTORS[bank] = hit
    return hit[1], fp


@tr.jit
def _round_up_f32(x64):
    """Upward FP32 cast of a non-negative FP64 value: RN cast, then one ulp up if it fell below."""
    x32 = x64.to(tl.float32)
    bumped = (x32.to(tl.int32, bitcast=True) + 1).to(tl.float32, bitcast=True)
    return tl.where(x32.to(tl.float64) < x64, bumped, x32)


@tr.jit
def encode_residual_f(
    A,
    Q2,
    META,
    D: tl.constexpr,
    X: tl.constexpr,
    HALF: tl.constexpr,
    GHI: tl.constexpr,
    MARG: tl.constexpr,
):
    row = tl.program_id(0)
    k = tl.arange(0, X)
    a = tl.load(A + row * D + k, k < D, 0).to(tl.float32)
    mx = tl.max(tl.abs(a), 0)
    sc = tl.where(
        mx > 0, libdevice.exp2(libdevice.ceil(libdevice.log2(mx / 448.0))), 1.0
    )
    q = (a / sc).to(Q2.dtype.element_ty)
    tl.store(Q2 + row * D + k, q, k < D)
    real = a.to(tl.float64)
    qf = q.to(tl.float32) * sc
    coarse = qf.to(tl.float64)
    tl.store(META + row * 8, sc)
    tl.store(
        META + row * 8 + 1,
        tl.sqrt(tl.sum(real * real, 0)).to(tl.float32) * 1.000001 + 1.0e-30,
    )
    er = real - coarse
    tl.store(
        META + row * 8 + 2,
        tl.sqrt(tl.sum(er * er, 0)).to(tl.float32) * 1.000001 + 1.0e-30,
    )
    hq32 = tl.sqrt(tl.sum(coarse * coarse, 0)).to(tl.float32) * 1.000001 + 1.0e-30
    tl.store(META + row * 8 + 3, hq32)
    r = a - qf
    mr = tl.max(tl.abs(r), 0)
    sr = tl.where(
        mr > 0, libdevice.exp2(libdevice.ceil(libdevice.log2(mr / 448.0))), 1.0
    )
    qr = (r / sr).to(Q2.dtype.element_ty)
    tl.store(Q2 + (HALF + row) * D + k, qr, k < D)
    rr = r.to(tl.float64)
    rc = (qr.to(tl.float32) * sr).to(tl.float64)
    e2 = rr - rc
    re32 = tl.sqrt(tl.sum(e2 * e2, 0)).to(tl.float32) * 1.000001 + 1.0e-30
    rq32 = tl.sqrt(tl.sum(rc * rc, 0)).to(tl.float32) * 1.000001 + 1.0e-30
    tl.store(META + row * 8 + 4, sr)
    tl.store(META + row * 8 + 5, re32)
    tl.store(META + row * 8 + 6, rq32)
    # B_q from the exact stored FP32 values, in FP64 with the margin, then rounded up to FP32
    b64 = (
        re32.to(tl.float64) + GHI * (hq32.to(tl.float64) + rq32.to(tl.float64))
    ) * MARG
    tl.store(META + row * 8 + 7, _round_up_f32(b64))


@tr.jit
def bound_from_acc_f(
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
    """libhead.bound_from_acc with the factored error; centre, endpoints, masks and stores unchanged."""
    pv = tl.program_id(0)
    pq = tl.program_id(1)
    vi = pv * BV + tl.arange(0, BV)
    hi = pq * QB + tl.arange(0, QB)
    mv = vi < V
    mq = hi < M
    ah = tl.load(ACC + vi[:, None] * N + hi[None, :], mv[:, None] & mq[None, :], 0.0)
    ar = tl.load(
        ACC + vi[:, None] * N + (M + hi)[None, :], mv[:, None] & mq[None, :], 0.0
    )
    ws = tl.load(WM + vi * 4, vi < V, 1.0)
    wc = tl.load(WM + vi * 4 + 3, vi < V, 0.0)
    af = tl.load(AF + vi, vi < V, 0.0)
    hs = tl.load(HM + hi * 8, hi < M, 1.0)
    hn = tl.load(HM + hi * 8 + 1, hi < M, 0.0)
    rs = tl.load(HM + hi * 8 + 4, hi < M, 1.0)
    bq = tl.load(HM + hi * 8 + 7, hi < M, 0.0)
    c = ah * ws[:, None] * hs[None, :] + ar * ws[:, None] * rs[None, :]
    error = (
        af[:, None] * hn[None, :] + wc[:, None] * bq[None, :] + 1.0e-6 * tl.abs(c)
    ) * 1.00001 + 1.0e-25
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


class FactoredLibHead(LibHead):
    """LibHead with the outward factored certificate. Provider, centre, threshold, selection and refinement inherited."""

    def __init__(self, bank, w, m, *, real, row_buffer=None, acc_buffer=None):
        require_supported_d(w.shape[1])
        super().__init__(
            bank, w, m, real=real, row_buffer=row_buffer, acc_buffer=acc_buffer
        )
        self.af, self.bank_fp = cached_row_factor(bank)
        if self.af.numel() != self.v:
            raise ValueError("row factor does not match the bank")

    def check_binding(self):
        if bank_fingerprint(self.bank) != self.bank_fp:
            raise ValueError(
                "bank metadata binding changed after head construction; rebuild the head and graphs"
            )

    def storage_bytes(self):
        out = super().storage_bytes()
        out["row_factor_shared_per_bank"] = self.af.numel() * 4
        return out

    def screening(self, h, save=False):
        m, d = self.m, self.d
        if not torch.cuda.is_current_stream_capturing():
            self.check_binding()
        if save and self.lorow is None:
            self.lorow = torch.empty((self.v, m), device=h.device, dtype=torch.float32)
        lorow = self.lorow if save else self.row
        self.kernels["encode"] = encode_residual_f[(m,)](
            h,
            self.q,
            self.hmeta,
            d,
            tr.next_power_of_2(d),
            m,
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
            out_dtype=torch.float32,
            use_fast_accum=False,
            out=self.acc,
        )
        self.kernels["bound"] = bound_from_acc_f[(self.nv, tr.cdiv(m, 32))](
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
            32,
            save,
            num_warps=4,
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
