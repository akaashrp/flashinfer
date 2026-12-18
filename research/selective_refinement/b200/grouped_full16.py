import torch

import own_tp4 as OWN
import policy_heads as PHM
from exact_heads_tmeta import K
from policy_heads import TF, FCK, KS, _cvt_pen_view


def _own_setup(self, own_rank, layout, cert=None):
    if layout not in OWN.LAYOUTS:
        raise ValueError(f"own_heads: layout {layout}")
    v = self.v if hasattr(self, "v") else self.wj.b.v
    if own_rank * v != self.lo or not 0 <= own_rank < self.world:
        raise ValueError(
            f"own_heads: rank {own_rank} does not own the caller shard origin {self.lo} (width {v})"
        )
    self.own_rank, self.own_layout, self.own_cyc = own_rank, layout, layout == "cyc128"
    if cert is not None:
        self.own_cert_kind = (
            cert  # not self.cert: the inherited BOOL certificate tensor
        )
        self.cert_k, self.cert_min = OWN.cert_params(cert, K, self.world)
        self.cert_red = torch.amin if self.cert_min else torch.amax
        if not self.wj.b.nv >= self.cert_k:
            raise ValueError(
                f"own_heads: {self.wj.b.nv} tiles cannot supply {self.cert_k} witnesses"
            )
        self.config = self.config + f"/own={layout}/cert={cert}"
    else:
        self.config = self.config + f"/own={layout}"


class FkOwn(PHM.FkHead):
    def __init__(self, *a, own_rank, layout, grouped_select=False, group_width=8, **kw):
        PHM.FkHead.__init__(self, *a, **kw)
        _own_setup(self, own_rank, layout)
        self.grouped_select = None
        if grouped_select:
            from group_local_owner import LocalGroupedSelector

            self.grouped_select = LocalGroupedSelector(
                self.m, self.v, self.z.device, KS, group_width=group_width
            )

    def __call__(self, y, pen_v, temp, tks, tps, keys):
        if pen_v.stride(1) != 1 or tuple(pen_v.shape) != (self.m, self.v):
            raise ValueError(
                f"penalty shard view {tuple(pen_v.shape)} {pen_v.stride()}"
            )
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
            raise ValueError(
                f"unexpected gathered layout {tuple(g.shape)} {g.stride()}"
            )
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
        self.JC.slot_noise(keys, self.ids, self.g)
        return FCK.consume_fused(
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
