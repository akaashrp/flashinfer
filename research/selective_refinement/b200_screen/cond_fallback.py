import types
import torch

import ca_consumer as CA
import wtopk_policy as WP


def _raw(f):
    f = getattr(
        f, "_torchdynamo_orig_callable", f
    )  # an already torch.compile'd attribute keeps the original
    if not isinstance(f, types.FunctionType):
        raise RuntimeError(f"expected a plain function, got {type(f).__name__}")
    return f


_SUPPORT = _raw(CA.support_from_topk)
_DECIDE = _raw(WP.compact_decide)
if (
    _SUPPORT.__code__.co_name != "support_from_topk"
    or _DECIDE.__code__.co_name != "compact_decide"
):
    raise RuntimeError("unexpected consumer functions")
_WIDE = {}


def wide(v):
    """(support, decide) with the sealed code objects and KS = v in their globals."""
    if v not in _WIDE:
        _WIDE[v] = (
            types.FunctionType(
                _SUPPORT.__code__,
                dict(_SUPPORT.__globals__, KS=v),
                "support_from_topk_v",
            ),
            types.FunctionType(
                _DECIDE.__code__, dict(_DECIDE.__globals__, KS=v), "compact_decide_v"
            ),
        )
    return _WIDE[v]


def dense_support(z, temp, tks, tps):
    """Tie-inclusive top-k-first then top-p over the full row: (ids [m, V], q [m, V], valid [m, V])."""
    support, _ = wide(z.shape[-1])
    vals, ids = torch.sort(z, dim=-1, descending=True)
    ids, q, valid, _ = support(vals, ids, temp, tks, tps)
    return ids, q, valid


def dense_draw(z, temp, tks, tps, coins):
    """Token IDs [m] from the dense extension with the given uniforms (the compact draw's conventions at width V)."""
    _, decide = wide(z.shape[-1])
    ids, q, _ = dense_support(z, temp, tks, tps)
    ids = torch.where(
        q > 0, ids, torch.full_like(ids, -1)
    )  # zero-probability slots first (see the contract)
    rows = z.shape[0]
    cand = torch.zeros((rows, 1), dtype=torch.int64, device=z.device)
    c0 = torch.empty((rows, 0), dtype=torch.float32, device=z.device)
    _, bonus = decide(ids, q, cand, c0, coins, rows, 1)
    return bonus


def overflow_mask(ovf, real, rowidx):
    """Bool [m]: overflowed real rows (index < device count `real`)."""
    return ovf & (rowidx < real)


def predicate(ovf, real, rowidx):
    """0-dim bool: some real row overflowed."""
    return overflow_mask(ovf, real, rowidx).any()


def masked_recover(dst, dense, mask):
    """Write the dense tokens into flagged rows of dst only; all other rows keep their compact tokens."""
    dst.copy_(torch.where(mask, dense, dst))


def run_if(pred, body):
    if torch.cuda.is_current_stream_capturing():
        g = torch.cuda.CUDAGraph.get_currently_capturing_graph()
        g.begin_capture_to_if_node(pred)
        try:
            body()
        finally:
            g.end_capture_to_conditional_node()
    elif bool(pred):
        body()


def warm(body):
    body()
    torch.cuda.synchronize()
