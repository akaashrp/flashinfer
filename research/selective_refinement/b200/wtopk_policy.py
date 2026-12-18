import torch
import triton as tr

from heads_cs import query_norm, bound_w16
from tiled import lower_reset_real, select_rows_real

K, KS = 20, 32
TILE = 128
try:
    from flashinfer import top_k as fi_top_k
except (
    Exception
):  # host tests bind CPU stand-ins explicitly; GPU runs require FlashInfer
    fi_top_k = None
try:
    from sglang.srt.speculative.uno_utils import _sparse_rejection_from_support
except Exception:
    _sparse_rejection_from_support = None
dev = "cuda"


def compact_support(z, temp, tks, tps):
    """Tie-inclusive top-k-first-top-p support over penalized scores (native cutoff rules); see module docstring."""
    vals, ids = fi_top_k(z, KS, sorted=True)
    kth = vals.gather(1, (tks.long() - 1).view(-1, 1))
    valid = vals >= kth
    overflow = vals[:, KS - 1] >= kth[:, 0]
    p = torch.softmax((vals / temp).masked_fill(~valid, float("-inf")), -1)
    c = torch.cumsum(p, -1)
    m = (c < tps.view(-1, 1)).sum(1, keepdim=True).clamp(max=KS - 1)
    q = p * (valid & (p >= p.gather(1, m)))
    return ids, q / q.sum(-1, keepdim=True), valid, overflow


def compact_decide(ids, q, cand, c0, c1, bs, n):
    order = ids.argsort(1)
    tid = ids.gather(1, order).view(bs, n, KS)
    tq = q.gather(1, order).view(bs, n, KS)
    did = cand[:, 1:].unsqueeze(-1)
    dq = torch.ones(did.shape, dtype=torch.float32, device=dev)
    count, bonus = _sparse_rejection_from_support(cand, tid, tq, did, dq, c0, c1)
    return count, bonus


def compact_outputs(count, bonus, cand, bs, n):
    j = torch.arange(n, device=dev).view(1, n)
    base = (torch.arange(bs, device=dev) * n).view(bs, 1)
    acc = torch.where(j <= count.view(bs, 1), base + j, torch.full_like(j, -1)).to(
        torch.int32
    )
    nxt = torch.cat([cand[:, 1:], cand[:, :1]], 1)
    pred = torch.where(
        j < count.view(bs, 1),
        nxt,
        torch.where(j == count.view(bs, 1), bonus.view(bs, 1), torch.zeros_like(nxt)),
    )
    return pred.to(torch.int32).view(-1), acc


FN = {
    "support": compact_support,
    "decide": compact_decide,
    "outputs": compact_outputs,
}  # the runner may compile these


def tile_minpen(pen, v, nv):
    """Per request, the most negative penalty in each 128-row tile: [bs, NV] FP32 from the dense [bs, V] penalty."""
    bs = pen.shape[0]
    if nv * TILE == v:
        return pen.view(bs, nv, TILE).amin(-1)
    pad = torch.zeros((bs, nv * TILE - v), device=pen.device, dtype=pen.dtype)
    return torch.cat([pen, pad], 1).view(bs, nv, TILE).amin(-1)


class WTopk:
    """W top-k composition on one W16Head body; family 'tile_cons' or 'kth'; cap = static union capacity (<= V)."""

    def __init__(self, body, family, cap, bs, n):
        if family not in ("tile_cons", "kth"):
            raise ValueError(family)
        if not KS <= cap <= body.v:
            raise ValueError(f"capacity {cap} outside [{KS}, {body.v}]")
        if body.m != bs * n:
            raise ValueError(f"body size {body.m} != bs * n = {bs * n}")
        if family == "tile_cons" and body.nv < K:
            raise ValueError(
                f"tile threshold needs at least {K} tiles, the body has {body.nv}"
            )
        if body.bv != TILE:
            raise ValueError(
                f"tile_minpen assumes the bound tile of {TILE} rows, the body uses {body.bv}"
            )
        self.b, self.family, self.cap, self.bs, self.n = body, family, int(cap), bs, n
        v, m, d = body.v, body.m, body.w.device
        if family == "kth" and body.lorow is None:
            body.lorow = torch.empty(
                (v, m), device=d, dtype=torch.float32
            )  # what screening(h, save=True) allocates
        if body.scores is None and getattr(body, "selective_scratch", None) is None:
            body.scores = torch.empty(
                (v, m), device=d, dtype=torch.bfloat16
            )  # what projection(h, save=True) allocates
        self.thr_in = torch.empty(
            (m, v if family == "kth" else body.nv), device=d, dtype=torch.float32
        )
        self.sc = torch.empty((m, self.cap), device=d, dtype=torch.float32)
        self.pos = torch.arange(self.cap, device=d)

    def buffers(self):
        b = self.b
        out = dict(
            bf16_output=b.y,
            row_up_bf16=b.row,
            tile_lo=b.lo,
            tile_up=b.up,
            best=b.best,
            worklist=b.rows,
            query_meta=b.hmeta,
            reduction_max=b.max,
            reduction_idx=b.idx,
            out=b.out,
            scores_bf16=b.scores,
            threshold_input=self.thr_in,
            union_scores=self.sc,
            positions=self.pos,
        )
        if self.family == "kth":
            out["lorow_fp32"] = b.lorow
        return out

    def screen(self, h):
        b = self.b
        m, d = b.m, b.d
        save = self.family == "kth"
        b.kernels["norm"] = query_norm[(m,)](
            h, b.hmeta, d, tr.next_power_of_2(d), num_warps=4, enable_fp_fusion=False
        )
        b.producer(h)
        b.kernels["bound"] = bound_w16[(b.nv, tr.cdiv(m, b.qb))](
            b.y,
            b.wmeta,
            b.af,
            b.hmeta,
            b.lo,
            b.up,
            b.row,
            b.lorow if save else b.row,
            b.real,
            b.v,
            m,
            b.bv,
            b.qb,
            save,
            num_warps=b.warps,
            enable_fp_fusion=False,
        )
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

    def threshold(self, pen):
        """pen: dense [bs, V] FP32 additive penalty (native acc_additive_penalties layout)."""
        b, bs, n = self.b, self.bs, self.n
        if self.family == "kth":
            torch.add(
                b.lorow.t().view(bs, n, b.v),
                pen.view(bs, 1, b.v),
                out=self.thr_in.view(bs, n, b.v),
            )
        else:
            mp = tile_minpen(pen, b.v, b.nv)  # [bs, NV]
            torch.add(
                b.lo.t().view(bs, n, b.nv),
                mp.view(bs, 1, b.nv),
                out=self.thr_in.view(bs, n, b.nv),
            )
        torch.amin(fi_top_k(self.thr_in, K)[0], 1, out=b.best)

    def select(self):
        b = self.b
        m = b.m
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

    def compact(self, pen, temp, tks, tps):
        b, bs, n = self.b, self.bs, self.n
        ids = b.rows[: self.cap].long()
        self.sc.copy_(b.scores[: self.cap].t())
        self.sc.view(bs, n, self.cap).add_(
            pen.index_select(1, ids.clamp(0, b.v - 1)).view(bs, 1, self.cap)
        )
        self.sc.masked_fill_(self.pos[None, :] >= b.count, float("-inf"))
        pos, q, valid, ovf = FN["support"](self.sc, temp, tks, tps)
        # slots past COUNT hold -inf (never valid, probability 0); clamp keeps their stale worklist IDs inside [0, V)
        return (
            b.rows[pos].long().clamp_(0, b.v - 1),
            q,
            valid,
            ovf | (b.count > self.cap),
        )

    def run(self, h, S):
        """S: static inputs (pen [bs, V], temp/tks/tps per row, cand, c0, c1). Returns (pred, acc, count, overflow, support)."""
        self.screen(h)
        self.threshold(S["pen"])
        self.select()
        self.b.projection(h, save=True)
        ids, q, valid, ovf = self.compact(S["pen"], S["tempq"], S["tksq"], S["tpsq"])
        count, bonus = FN["decide"](
            ids, q, S["cand"], S["c0"], S["c1"], self.bs, self.n
        )
        pred, acc = FN["outputs"](count, bonus, S["cand"], self.bs, self.n)
        return pred, acc, count, ovf, (ids, q, valid)
