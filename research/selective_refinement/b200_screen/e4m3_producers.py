import time

import torch
import triton as tr

import ring
from libhead import LibHead, bound_from_acc
from tiled import lower_reset_real, select_rows_real

CUTE = {
    "cute1": dict(two_cta=False, cluster=(1, 1)),
    "cute1c2": dict(two_cta=False, cluster=(2, 1)),
    "cute2": dict(two_cta=True, cluster=(2, 1)),
}
RINGS = {
    "ringS4": dict(k=4, mode="serial"),
    "ringS10": dict(k=10, mode="serial"),
    "ringD4": dict(k=4, mode="double"),
    "ringD10": dict(k=10, mode="double"),
}
COMPILED = {}
COMPILE_SECONDS = {}


def n_tile(n):
    """Frozen rule: the fewest N tiles of at most 256 columns, each a multiple of 32 (N384 -> two tiles of 192)."""
    tiles = -(-n // 256)
    return 32 * (-(-n // (32 * tiles)))


def cute_gemm(config, n):
    """Compiled TVM-FFI closure for (config, N_t); symbolic M/N/K as in FlashInfer's own wrapper."""
    import cutlass
    from flashinfer.gemm.kernels.bmm_fp8_blackwell import PersistentDenseGemmKernel
    from flashinfer.gemm.kernels import bmm_fp8_wrapper as W

    nt = n_tile(n)
    c = CUTE[config]
    key = (config, nt)
    if key not in COMPILED:
        t0 = time.time()
        k = PersistentDenseGemmKernel(
            cutlass.Float32,
            c["two_cta"],
            (256 if c["two_cta"] else 128, nt),
            c["cluster"],
            True,
            1,
            "m",
        )
        fakes = W._create_fake_tensors(
            cutlass.Float8E4M3FN, cutlass.Float32, "k", "k", "n"
        )
        COMPILED[key] = (k, W._compile_and_create_tensor_api(k, *fakes, c["cluster"]))
        COMPILE_SECONDS[f"{config}:{nt}"] = time.time() - t0
    return COMPILED[key]


class CuteHead(LibHead):
    def __init__(self, bank, w, m, *, real, config, row_buffer=None, acc_buffer=None):
        super().__init__(
            bank, w, m, real=real, row_buffer=row_buffer, acc_buffer=acc_buffer
        )
        self.config = config
        self.scale = torch.ones(1, device=w.device, dtype=torch.float32)
        self.kernel, self.api = cute_gemm(config, self.n)
        ok = self.kernel.can_implement(
            (self.v, self.n, self.d, 1), *self._dtypes(), "k", "k", "n"
        )
        if not ok:
            raise ValueError(
                f"{config} cannot implement V={self.v} N={self.n} D={self.d}"
            )
        self.a3 = self.bank.q.unsqueeze(0)  # (1, V, D), K-major
        self.b3 = self.q.t().unsqueeze(0)  # (1, D, N), K-major
        self.c3 = self.acc.unsqueeze(0)  # (1, V, N), N-major

    @staticmethod
    def _dtypes():
        import cutlass

        return cutlass.Float8E4M3FN, cutlass.Float8E4M3FN, cutlass.Float32

    def gemm(self):
        import tvm_ffi

        with tvm_ffi.use_torch_stream():
            self.api(self.a3, self.b3, self.c3, self.scale)

    def screening(self, h, save=False):
        from residual import encode_residual

        m, d = self.m, self.d
        if save and self.lorow is None:
            self.lorow = torch.empty((self.v, m), device=h.device, dtype=torch.float32)
        lorow = self.lorow if save else self.row
        self.kernels["encode"] = encode_residual[(m,)](
            h,
            self.q,
            self.hmeta,
            d,
            tr.next_power_of_2(d),
            m,
            num_warps=4,
            enable_fp_fusion=False,
        )
        self.gemm()
        self.kernels["bound"] = bound_from_acc[(self.nv, tr.cdiv(m, 32))](
            self.acc,
            self.wmeta,
            self.hmeta,
            self.lo,
            self.up,
            self.row,
            lorow,
            self.real,
            self.v,
            m,
            self.n,
            d,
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


def bound_chunk(b, acc, v0, v1, t0, t1, lorow, save):
    return bound_from_acc[(t1 - t0, tr.cdiv(b.m, 32))](
        acc,
        b.wmeta.reshape(-1)[4 * v0 : 4 * v1],
        b.hmeta,
        b.lo[t0:t1],
        b.up[t0:t1],
        b.row[v0:v1],
        lorow[v0:v1],
        b.real,
        v1 - v0,
        b.m,
        b.n,
        b.d,
        b.bv,
        32,
        save,
        num_warps=4,
        enable_fp_fusion=False,
    )


class RingBackend:
    """GPU backend for ring.execute: streams, events and the per-op launches of the existing kernels."""

    def __init__(self, head, h, lorow, save):
        self.head, self.h, self.lorow, self.save = head, h, lorow, save
        self.events = {}

    def stream(self, name):
        return torch.cuda.current_stream() if name == "main" else self.head.side[name]

    def wait(self, stream, ev):
        self.stream(stream).wait_event(self.events[ev])

    def record(self, stream, ev):
        e = torch.cuda.Event()
        e.record(self.stream(stream))
        self.events[ev] = e

    def launch(self, op):
        b = self.head
        m, d = b.m, b.d
        with torch.cuda.stream(self.stream(op["stream"])):
            if op["kind"] == "encode":
                from residual import encode_residual

                b.kernels["encode"] = encode_residual[(m,)](
                    self.h,
                    b.q,
                    b.hmeta,
                    d,
                    tr.next_power_of_2(d),
                    m,
                    num_warps=4,
                    enable_fp_fusion=False,
                )
            elif op["kind"] == "gemm":
                v0, v1 = op["rows"]
                torch._scaled_mm(
                    b.bank.q[v0:v1],
                    b.q.t(),
                    b.one,
                    b.one,
                    out_dtype=torch.float32,
                    use_fast_accum=False,
                    out=b.slot(op["slot"], v0, v1),
                )
            elif op["kind"] == "bound":
                (v0, v1), (t0, t1) = op["rows"], op["tiles"]
                lorow = self.lorow if self.save else b.row
                b.kernels["bound"] = bound_chunk(
                    b, b.slot(op["slot"], v0, v1), v0, v1, t0, t1, lorow, self.save
                )
            elif op["kind"] == "lower":
                b.kernels["lower"] = lower_reset_real[(m,)](
                    b.lo,
                    b.best,
                    b.count,
                    b.err,
                    b.real,
                    m,
                    b.nv,
                    tr.next_power_of_2(b.nv),
                    num_warps=4,
                )
            elif op["kind"] == "select":
                b.kernels["select"] = select_rows_real[(tr.cdiv(b.v, 256),)](
                    b.row,
                    b.best,
                    b.rows,
                    b.count,
                    b.real,
                    b.v,
                    m,
                    256,
                    32,
                    tr.cdiv(m, 32),
                    num_warps=4,
                )
            # fork / join carry only their waits and the recorded event


class RingHead(LibHead):
    def __init__(self, bank, w, m, *, real, k, mode, row_buffer=None, acc_buffer=None):
        super().__init__(
            bank, w, m, real=real, row_buffer=row_buffer, acc_buffer=acc_buffer
        )
        self.k, self.mode = k, mode
        self.ops = ring.schedule(self.v, k, mode)
        self.chunk = max(v1 - v0 for v0, v1 in ring.chunks(self.v, k))
        self.side = (
            {"gemm": torch.cuda.Stream(), "bound": torch.cuda.Stream()}
            if mode == "double"
            else {}
        )
        if mode != "full":
            flat = self.acc.reshape(-1)
            self.nslots = ring.SLOTS[mode]
            if flat.numel() < self.nslots * self.chunk * self.n:
                raise ValueError("accumulator view cannot hold the ring slots")
            self.slots = [
                flat[i * self.chunk * self.n : (i + 1) * self.chunk * self.n].view(
                    self.chunk, self.n
                )
                for i in range(self.nslots)
            ]

    def slot(self, s, v0, v1):
        return self.acc[v0:v1] if self.mode == "full" else self.slots[s][: v1 - v0]

    def storage_bytes(self):
        out = (
            super().storage_bytes()
        )  # 'fp32_accumulator': the inherited V x N view (backing)
        out["fp32_accumulator_logical_active"] = (
            (self.v if self.mode == "full" else self.nslots * self.chunk) * self.n * 4
        )
        return out

    def screening(self, h, save=False):
        if save and self.lorow is None:
            self.lorow = torch.empty(
                (self.v, self.m), device=h.device, dtype=torch.float32
            )
        ring.execute(self.ops, RingBackend(self, h, self.lorow, save))
