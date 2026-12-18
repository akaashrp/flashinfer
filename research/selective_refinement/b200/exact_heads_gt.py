import torch
import triton as tr

import exact_heads_tmeta as EXT
from exact_heads_tmeta import K, PH, STAGES_D6, kth_cutoff_reset_to
import floor_select as FS
from pertile import select_rows_tiles
from gd6_kernels import QT, refine_groups_direct_ps
from gt_kernels import select_rows_tiles_xmax, floor_select_k_groups


class PkExactDirect6F512TG(EXT.PkExactDirect6F512T):
    def __init__(self, *a, **kw):
        EXT.PkExactDirect6F512T.__init__(self, *a, **kw)
        b = self.wj.ca.b
        if b.rbh != QT or b.nt != tr.cdiv(b.m, QT):
            raise RuntimeError(
                f"grouped tail: query tile {b.rbh} / {b.nt} is not the select / refine tile {QT}"
            )
        self.nt_g = b.nt
        self.work_g = torch.zeros(
            self.nt_g * b.v, device=b.rows.device, dtype=torch.int32
        )
        self.count_g = torch.zeros(self.nt_g, device=b.rows.device, dtype=torch.int32)
        self.g_prog = b.p * b.nt
        self.config = self.config + f"/grouped_direct_balanced_G{self.g_prog}"

    def __call__(self, h, pen, temp, tks, tps, keys):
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
            K,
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
            torch.amax(gf.view(self.m, self.world, 4)[:, :, 0], 1, out=b.best)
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
            b.kernels["select"] = select_rows_tiles_xmax[(tr.cdiv(b.v, 256),)](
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
        g2 = self.gather(self.send_k.view(torch.bfloat16))
        if (
            tuple(g2.shape) != (self.m, self.world * PH.KS * 4)
            or g2.stride(1) != 1
            or g2.stride(0) % 2
        ):
            raise ValueError(
                f"unexpected gathered layout {tuple(g2.shape)} {g2.stride()}"
            )
        self.gathered = g2
        PH.TF.merge_pairs[(self.m,)](
            g2.view(torch.int32),
            self.vals,
            self.ids,
            g2.stride(0) // 2,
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
