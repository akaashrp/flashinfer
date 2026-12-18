import torch
import triton as tr

import own_tp4 as OWN
import native_boundary as NB
from exact_heads_tmeta import (
    K,
    PH,
    STAGES_D6,
    refine_direct_ps,
    refine_direct_ps_eok,
    kth_cutoff_reset_to,
)
from exact_heads_gt import (
    FS,
    QT,
    refine_groups_direct_ps,
    select_rows_tiles,
    floor_select_k_groups,
)
from policy_heads import TF, KS, _cvt_pen_view


def p5_native(
    self,
    h,
    pen,
    temp,
    tks,
    tps,
    keys,
    tail,
    y_fb,
    pen_src,
    gemm_fb,
    sampling,
    seed,
    offset,
    out_tok,
):
    if self.temp_owner is None:
        self.temp.copy_(temp)
    elif (
        temp.data_ptr() != self.temp_owner.data_ptr()
        or temp.shape != self.temp_owner.shape
    ):
        raise RuntimeError("tmeta: temp is not the bound published owner")
    self.own.copy_(h)
    wj = self.wj
    b = wj.b
    wj.screen(self.own)
    b.kernels["cutoff"] = kth_cutoff_reset_to[(b.m,)](
        wj.thr_in,
        self.lane0,
        4,
        b.count,
        b.err,
        b.real,
        b.m,
        wj.nvp,
        tr.next_power_of_2(wj.nvp),
        self.cert_k,
        num_warps=4,
    )
    g = self.xch.gather(self.xch.pack)
    self.xch_launches += 1  # the stock gatherer on the unchanged pack
    self.xch_launches_captured += int(torch.cuda.is_current_stream_capturing())
    if (
        tuple(g.shape) != (self.m, 8 * self.world)
        or g.stride(1) != 1
        or g.stride(0) % 2
    ):
        raise ValueError(
            f"tmeta: unexpected gathered threshold layout {tuple(g.shape)} {g.stride()}"
        )
    gf = g.view(torch.float32)
    self.count_g.zero_()  # gt: grouped worklist counts (G-D6)
    if getattr(self, "force_post_xch", None) is not None:
        self.cert_red(gf.view(self.m, self.world, 4)[:, :, 0], 1, out=b.best)
        torch.maximum(b.best, self.force_post_xch, out=b.best)
        b.kernels["select"] = select_rows_tiles[(tr.cdiv(b.v, 256),)](
            b.row,
            b.best,
            self.work_g,
            self.count_g,
            b.real,
            b.v,
            b.m,
            256,
            QT,
            self.nt_g,
            num_warps=4,
        )
    else:
        b.kernels["select"] = OWN.select_rows_tiles_xred[(tr.cdiv(b.v, 256),)](
            b.row,
            gf,
            gf.stride(0),
            self.world,
            b.best,
            self.work_g,
            self.count_g,
            b.real,
            b.v,
            b.m,
            256,
            QT,
            self.nt_g,
            self.cert_min,
            num_warps=4,
        )
    ca = wj.ca
    b = ca.b
    b.kernels["refine"] = refine_groups_direct_ps[(self.g_prog,)](
        b.w,
        self.own,
        self.work_g,
        self.count_g,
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
        QT,
        self.g_prog,
        self.nt_g,
        tr.next_power_of_2(self.nt_g),
        tr.next_power_of_2(b.m),
        num_warps=4,
        num_stages=STAGES_D6,
    )
    fs = self.fsel  # gt: the C512 head's own FloorSelectCap buffers, grouped map
    floor_select_k_groups[(self.m,)](
        ca.sc,
        ca.sc.stride(0),
        ca.lengths,
        wj.b.best,
        b.real,
        self.work_g,
        fs.wsv,
        fs.wsi,
        self.vs,
        self.is_,
        fs.ovf,
        b.v - 1,
        ca.sc.shape[1],
        b.v,
        QT,
        KS=FS.KS,
        CAP=fs.cap,
        BLK=FS.BLK,
        num_warps=4,
    )
    vals, ids = self.vs, self.is_
    NB.pack_pairs_own_mark[(self.m,)](
        vals,
        ids,
        self.send_k,
        self.lo,
        vals.stride(0),
        ids.stride(0),
        self.wj.b.err,
        self.wj.ca.b.err,
        PH.KS,
        self.own_rank,
        self.world,
        self.own_cyc,
        NB.MARK,
        num_warps=1,
    )  # native: raw marker
    g2 = self.gather(self.send_k.view(torch.bfloat16))
    if (
        tuple(g2.shape) != (self.m, self.world * PH.KS * 4)
        or g2.stride(1) != 1
        or g2.stride(0) % 2
    ):
        raise ValueError(f"unexpected gathered layout {tuple(g2.shape)} {g2.stride()}")
    self.gathered = g2
    tail.authenticate(
        g2.view(torch.int32)
    )  # native: both raw rank lanes, before the merge
    PH.TF.merge_pairs[(self.m,)](
        g2.view(torch.int32),
        self.vals,
        self.ids,
        g2.stride(0) // 2,
        PH.KS,
        self.world * PH.KS,
        num_warps=1,
    )
    return tail(
        self.vals,
        self.ids,
        self.real,
        y_fb,
        pen_src,
        temp,
        gemm_fb,
        sampling,
        seed,
        offset,
        out_tok,
    )  # native tail


def g16c_native(
    self,
    y,
    pen_v,
    temp,
    tks,
    tps,
    keys,
    tail,
    real,
    pen_src,
    sampling,
    seed,
    offset,
    out_tok,
):
    if pen_v.stride(1) != 1 or tuple(pen_v.shape) != (self.m, self.v):
        raise ValueError(f"penalty shard view {tuple(pen_v.shape)} {pen_v.stride()}")
    if self.grouped_select is None:
        _cvt_pen_view[(self.m, self.nb)](
            y,
            pen_v,
            self.z,
            self.v,
            pen_v.stride(0),
            self.bv,
            num_warps=4,
            enable_fp_fusion=False,
        )
        v, i = self.local_topk(self.z)
    else:
        v, i = self.grouped_select(y, pen_v, self.local_topk)
    OWN.pack_pairs_own[(self.m,)](
        v,
        i,
        self.send_k,
        self.lo,
        v.stride(0),
        i.stride(0),
        KS,
        self.own_rank,
        self.world,
        self.own_cyc,
        num_warps=1,
    )
    g = self.gather(self.send_k.view(torch.bfloat16))
    if (
        tuple(g.shape) != (self.m, self.world * KS * 4)
        or g.stride(1) != 1
        or g.stride(0) % 2
    ):
        raise ValueError(f"unexpected gathered layout {tuple(g.shape)} {g.stride()}")
    self.gathered = g
    TF.merge_pairs[(self.m,)](
        g.view(torch.int32),
        self.vals,
        self.ids,
        g.stride(0) // 2,
        KS,
        self.world * KS,
        num_warps=1,
    )
    return tail(
        self.vals,
        self.ids,
        real,
        y,
        pen_src,
        temp,
        None,
        sampling,
        seed,
        offset,
        out_tok,
    )  # native tail
