import torch
import triton as tr
import triton.language as tl

import policy_heads as PH
import wtopk_policy as WP
from exact_kernels import kth_cutoff_reset, refine_direct_ps
from exact_kernels_xch import refine_direct_ps_eok

K = 20
STAGES_D6 = 6


def _exact_cls():
    base = PH._ps_k_cls()

    class ShardThrExact(base):
        def screen(self, h):  # ShardThrPSK.screen without lower_reset_real
            b = self.b
            m, d = b.m, b.d
            b.kernels["norm"] = WP.query_norm[(m,)](
                h,
                b.hmeta,
                d,
                tr.next_power_of_2(d),
                num_warps=4,
                enable_fp_fusion=False,
            )
            b.producer(h)
            b.kernels["bound"] = PH.PSK.bound_w16_thr_ps[(b.nv, tr.cdiv(m, b.qb))](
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

        def threshold(self, pen):  # exact K-th witness + reset, one launch
            b = self.b
            b.kernels["cutoff"] = kth_cutoff_reset[(b.m,)](
                self.thr_in,
                b.best,
                b.count,
                b.err,
                b.real,
                b.m,
                self.nvp,
                tr.next_power_of_2(self.nvp),
                K,
                num_warps=4,
            )

    return ShardThrExact


class PkExact(PH.PkStrided):
    """E3: current PkStrided with the exact cutoff kernel (stages-3 tiled refinement and compaction unchanged)."""

    def __init__(self, *a, **kw):
        PH.PkStrided.__init__(self, *a, **kw)
        self.wj = _exact_cls()(self.body, "tile_cons", self.m, 1, 0)
        self.rec.b = self.wj.ca.b
        if self.wj.b is not self.wj.ca.b or self.thr_shape_ok() is False:
            raise RuntimeError("exact cutoff: unexpected head layout")
        self.config = self.config + "/exact_cutoff"

    def thr_shape_ok(self):
        t = self.wj.thr_in
        return (
            tuple(t.shape) == (self.m, self.wj.nvp)
            and t.stride(0) == self.wj.nvp
            and self.wj.nvp >= self.wj.b.nv >= K
        )


class PkExactDirect6(PkExact):
    """D6: E3's cutoff plus refine_direct_ps at num_stages 6 in place of projection + ca_compact_ps + lengths."""

    def __init__(self, *a, **kw):
        PkExact.__init__(self, *a, **kw)
        ca = self.wj.ca
        b = ca.b
        if (
            tuple(ca.sc.shape) != (b.m, b.v)
            or ca.sc.stride(0) != b.v
            or tuple(ca.lengths.shape) != (b.m,)
            or ca.lengths.dtype != torch.int32
        ):
            raise RuntimeError(
                "direct store: consumer layout is not [M, V] FP32 / [M] int32"
            )
        self.config = self.config + f"/direct_store_s{STAGES_D6}"

    def __call__(
        self, h, pen, temp, tks, tps, keys
    ):  # PkStrided.__call__ with the refinement section replaced
        self.temp.copy_(temp)
        self.own.copy_(h)
        wj = self.wj
        wj.screen(self.own)
        wj.threshold(self.pen_v)
        if self.xch is not None:
            wj.b.best.copy_(self.xch(wj.b.best))
            self.xch_launches += (
                1  # exactly as ajoint_ps.AJointIPStrided; every rank joins
            )
            self.xch_launches_captured += int(torch.cuda.is_current_stream_capturing())
        if getattr(self, "force_post_xch", None) is not None:
            torch.maximum(wj.b.best, self.force_post_xch, out=wj.b.best)
        wj.select()
        ca = wj.ca
        b = ca.b
        rk = refine_direct_ps if self.xch is None else refine_direct_ps_eok
        b.kernels["refine"] = rk[(b.p * b.nt,)](
            b.w,
            self.own,
            b.rows,
            b.count,
            self.pen_v,
            self.pstride,
            ca.sc,
            ca.lengths,
            b.err,
            b.v,
            b.d,
            b.m,
            ca.n,
            64,
            b.bd,
            b.rbh,
            b.p,
            tr.next_power_of_2(b.m),
            num_warps=4,
            num_stages=STAGES_D6,
        )
        vals, ids = self.SP.ragged(
            ca.topk(ca.sc, ca.offsets, ca.lengths, PH.KS),
            ca.sc,
            b.rows,
            b.v,
            self.vs,
            self.is_,
        )
        PH.TF.pack_pairs[(self.m,)](
            vals,
            ids,
            self.send_k,
            self.lo,
            vals.stride(0),
            ids.stride(0),
            PH.KS,
            num_warps=1,
        )
        g = self.gather(self.send_k.view(torch.bfloat16))
        if (
            tuple(g.shape) != (self.m, self.world * PH.KS * 4)
            or g.stride(1) != 1
            or g.stride(0) % 2
        ):
            raise ValueError(
                f"unexpected gathered layout {tuple(g.shape)} {g.stride()}"
            )
        self.gathered = g
        PH.TF.merge_pairs[(self.m,)](
            g.view(torch.int32),
            self.vals,
            self.ids,
            g.stride(0) // 2,
            PH.KS,
            self.world * PH.KS,
            num_warps=1,
        )
        self.JC.slot_noise(keys, self.ids, self.g)
        out = PH.FCK.consume_fused(
            self.vals,
            self.ids,
            temp,
            tks,
            tps,
            None,
            None,
            0.0,
            self.g,
            out=self.out,
            tkf=True,
        )
        self.cert.copy_(out[1])
        self.rec.detect(self.cert, self.real, self.mask)
        return out
