from types import MethodType
import triton as tr
import exact_heads_xch as EXX
import pen_stride_k_live as LIVE

WP = EXX.WP


def _screen_live(self, h):
    b = self.b
    m, d = b.m, b.d
    b.kernels["norm"] = WP.query_norm[(m,)](
        h, b.hmeta, d, tr.next_power_of_2(d), num_warps=4, enable_fp_fusion=False
    )
    b.producer(h)
    b.kernels["bound"] = LIVE.bound_w16_thr_ps_live[(b.nv, tr.cdiv(m, b.qb))](
        b.y,
        b.wmeta,
        b.af,
        b.hmeta,
        b.lo,
        b.up,
        b.row,
        b.row,
        b.real,
        b.pen_src,
        b.pen_src.stride(0),
        b.temp_src,
        b.summ,
        self.thr_in,
        b.v,
        m,
        b.bv,
        b.qb,
        False,
        self.nvp,
        self.mode,
        num_warps=b.warps,
        enable_fp_fusion=False,
    )


def bind_served(owner):
    w = owner.wj
    b = w.b
    if (
        type(owner).__name__ != "GTOwn"
        or type(w).__name__ != "ShardThrExact"
        or w.screen.__func__.__module__ != "exact_heads_xch"
        or "screen" in vars(w)
        or w.mode != 0
        or (b.bv, b.qb, b.warps) != (128, 32, 4)
        or b.v != 124160
        or b is not owner.body
        or (
            b.producer.name != "2cta-m256n96k128-BFloat16"
            if b.m in (72, 80)
            else (
                b.producer.name != "2cta-m256n64k128-BFloat16"
                if b.m == 40
                else (
                    b.m not in (12, 16, 24, 32)
                    or b.producer.name != "1cta-m128n32k128-BFloat16"
                )
            )
        )
    ):
        raise ValueError("Live bound requires the measured TP2 grouped N96 path")
    w.screen = MethodType(_screen_live, w)
    return dict(rows=b.m, vocabulary=b.v, producer=b.producer.name, mode=w.mode)


def runtime(owner):
    b = owner.wj.b
    k = b.kernels["bound"]
    if (
        k.name != "bound_w16_thr_ps_live"
        or owner.wj.screen.__func__ is not _screen_live
    ):
        raise RuntimeError("served TP2 bound does not use the qualified live kernel")
    return dict(
        kernel=k.name,
        registers=k.n_regs,
        smem=k.metadata.shared,
        rows=b.m,
        vocabulary=b.v,
        producer=b.producer.name,
    )
