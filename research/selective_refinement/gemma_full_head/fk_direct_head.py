import torch
import triton as tr
import triton.language as tl

import policy_heads as PH
import tail_fused as TF
from policy_heads import FCK, KS


@tr.jit
def _promote_slots(V, OUT, KSZ: tl.constexpr):
    """Row q: OUT[q, s] = fl32(V[q, s]) + 0.0 for the KSZ selected BF16 values (contiguous [m, KSZ] in and out)."""
    q = tl.program_id(0)
    s = tl.arange(0, KSZ)
    v = tl.load(V + q * KSZ + s).to(tl.float32)
    tl.store(OUT + q * KSZ + s, v + 0.0)


class FkHeadDirect(PH.FkHead):
    def __init__(self, m, lo, hi, world, gather, device, bv=2048):
        PH.FkHead.__init__(self, m, lo, hi, world, gather, device, bv=bv)
        self.z = None  # fdirect: no dense score plane
        self.v32 = torch.empty((m, KS), device=device, dtype=torch.float32)
        self.config = f"F_direct/KS{KS}/tkf/bf16sel"

    def __call__(self, y, pen_v, temp, tks, tps, keys):
        if (
            y.dtype != torch.bfloat16
            or y.stride(1) != 1
            or tuple(y.shape) != (self.m, self.v)
        ):
            raise ValueError(
                f"fdirect: y must be the [m, V] BF16 owner rows, got {tuple(y.shape)} {y.dtype} {y.stride()}"
            )
        v, i = self.local_topk(y)  # fdirect: topk_clusters_exact on BF16 (no z)
        if (
            v.dtype != torch.bfloat16
            or tuple(v.shape) != (self.m, KS)
            or not v.is_contiguous()
            or i.dtype != torch.int64
        ):
            raise ValueError(
                f"fdirect: selector returned {tuple(v.shape)} {v.dtype} / {i.dtype}"
            )
        _promote_slots[(self.m,)](v, self.v32, KS, num_warps=1, enable_fp_fusion=False)
        TF.pack_pairs[(self.m,)](
            self.v32,
            i,
            self.send_k,
            self.lo,
            self.v32.stride(0),
            i.stride(0),
            KS,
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
