import os, re, time
from pathlib import Path
import torch

import cond_fallback as CF  # imported first, as on_headsj does, before anything compiles a consumer
import on_heads9 as B9
import sharded_w as SW
import pub_fused as PF
import fjoint as FJ
import ajoint_ip as AIP
import ajoint_ps as APS
import fast_head as FH
import policy_heads as PH
import tk_guard as TG  # tk: fused domain guard
import exact_heads as EXH
import own_tp4 as OPUB
import fixed_contract as QL99
import m24_contract as M24
import bound_live_tp2 as BLIVE
import exact_heads_xch as EXX

SELECTED = (
    1,
    2,
    4,
    8,
    12,
    16,
    24,
    32,
    40,
    48,
    56,
    64,
    72,
    80,
    88,
    96,
    104,
    112,
    120,
    128,
    136,
    144,
    152,
    160,
    168,
    176,
    184,
    192,
    200,
    208,
    216,
    224,
    232,
    240,
    248,
    256,
    272,
    288,
    304,
    320,
    336,
    352,
    368,
    384,
    400,
    416,
    432,
    448,
    464,
    480,
    496,
    512,
)
SUPPORT = tuple(int(x) for x in os.environ.get("E294T_SUPPORT", "48").split(",") if x)
PK_CONTRACT = os.environ.get(
    "E294T_PK_CONTRACT", "sr-local"
)  # xch-live: sr-local (C / N, unchanged) | rne-shared (U)
if PK_CONTRACT not in (
    "sr-local",
    "rne-shared",
    "rne-shared-c512",
    "rne-shared-c512t",
    "rne-shared-c512tg",
    "rne-shared-c512tgx",
    "rne-shared-cq",
    "rne-shared-cq96",
    "rne-shared-cq96x",
    "rne-shared-cqc",
    "rne-shared-cqcf",
    "rne-shared-cqf",
):
    raise RuntimeError(
        f"E294T_PK_CONTRACT {PK_CONTRACT!r}: admits sr-local, rne-shared, rne-shared-c512, rne-shared-c512t or rne-shared-c512tg"
    )
RNE_SHARED = PK_CONTRACT in (
    "rne-shared",
    "rne-shared-c512",
    "rne-shared-c512t",
    "rne-shared-c512tg",
    "rne-shared-c512tgx",
    "rne-shared-cq",
    "rne-shared-cq96",
    "rne-shared-cq96x",
    "rne-shared-cqc",
    "rne-shared-cqcf",
    "rne-shared-cqf",
)
C512_HEADS = PK_CONTRACT in (
    "rne-shared-c512",
    "rne-shared-c512t",
    "rne-shared-c512tg",
    "rne-shared-c512tgx",
)
T_BUCKETS = (
    (32, 40, 48, 56)
    if PK_CONTRACT in ("rne-shared-c512t", "rne-shared-c512tg", "rne-shared-c512tgx")
    else ()
)
GT_BUCKETS = (
    (72, 80)
    if PK_CONTRACT == "rne-shared-c512tg"
    else ((72, 80, 88, 104) if PK_CONTRACT == "rne-shared-c512tgx" else ())
)
CQ_BUCKETS = (
    (72, 80, 88, 96, 104, 112, 120, 128)
    if PK_CONTRACT in ("rne-shared-cqc", "rne-shared-cqcf")
    else (72, 80, 88, 104)
    if PK_CONTRACT == "rne-shared-cq96x"
    else (
        (88, 104)
        if PK_CONTRACT in ("rne-shared-cq", "rne-shared-cqf", "rne-shared-cq96")
        else ()
    )
)
CQ_HEAD = (
    "gt"
    if PK_CONTRACT
    in ("rne-shared-cq", "rne-shared-cq96", "rne-shared-cq96x", "rne-shared-cqc")
    else ("full" if PK_CONTRACT in ("rne-shared-cqf", "rne-shared-cqcf") else None)
)
CQ_N96 = (
    (72, 80, 88, 96)
    if PK_CONTRACT == "rne-shared-cqc"
    else (72, 80, 88)
    if PK_CONTRACT == "rne-shared-cq96x"
    else ((88,) if PK_CONTRACT == "rne-shared-cq96" else ())
)
CQ_N96_CFG = dict(
    mma_tiler_mnk=(256, 96, 128),
    cluster_shape_mn=(2, 1),
    use_2cta_instrs=True,
    c_dtype="BFloat16",
)
CQ_N96_NAME, CQ_N128_NAME = "2cta-m256n96k128-BFloat16", "2cta-m256n128k128-BFloat16"

import hashlib as _hl

LOWP5 = tuple(
    sorted(int(x_) for x_ in os.environ.get("E294T_LOWP5", "").split(",") if x_)
)
LOWP5_PROJ = {
    12: "cublas",
    16: "cublas",
    24: "deepgemm",
    32: "deepgemm",
    40: "deepgemm",
}
LP_SEED = os.environ.get("E294T_LP_SEED", "")
LP_ALT = os.environ.get("E294T_LP_ALT", "gfz")
NATIVE3 = LP_ALT == "native3"
LP_LABELS = (
    ("P5", "G16", "L")
    if NATIVE3
    else (("P5", "L") if LP_ALT == "ext" else ("P5", "G16"))
)
LP_SPLIT_W = (
    tuple(
        sorted(
            int(x_) for x_ in os.environ.get("E294T_LP_SPLIT_W", "").split(",") if x_
        )
    )
    or LOWP5
)
LP_EXT = os.environ.get("E294LP") == "1" and LP_ALT in ("ext", "native3")
ND_ROWS = max(LP_SPLIT_W) if NATIVE3 else 0
NATIVE_PUB = dict(P5=0, G16=0, L=0)
LP_FIXED = os.environ.get("E294T_LP_FIXED") or None
if LP_FIXED is not None and (not NATIVE3 or LP_FIXED not in LP_LABELS):
    raise RuntimeError(
        f"m16f: E294T_LP_FIXED {LP_FIXED!r} needs native3 and one of {LP_LABELS}"
    )
if NATIVE3 and os.environ.get("FLASHINFER_TOPK_ALGO") is not None:
    raise RuntimeError(
        "m16n: FLASHINFER_TOPK_ALGO must be unset (the native radix dispatch of L and of the strict recoveries)"
    )
if (
    LP_ALT not in ("gfz", "ext", "native3")
    or not set(LP_SPLIT_W) <= set(LOWP5)
    or (
        LP_ALT in ("ext", "native3")
        and (not LP_EXT or LP_SPLIT_W != QL99.SPLIT or LOWP5 != QL99.LOWP5)
    )
):
    raise RuntimeError(
        f"m16l: E294T_LP_ALT {LP_ALT!r} / split {LP_SPLIT_W}: ext needs E294LP=1 and split widths 16,24,32 within the plan"
    )
if LOWP5 and (
    PK_CONTRACT != "rne-shared-cqc"
    or not set(LOWP5) <= set(LOWP5_PROJ)
    or not LP_SEED.isdigit()
):
    raise RuntimeError(
        f"lowp5: E294T_LOWP5 {LOWP5} needs rne-shared-cqc, widths within 12 / 16 / 24 and an integer E294T_LP_SEED"
    )
CQ_ROUTE = LOWP5 if LOWP5 else CQ_BUCKETS
# under the plan every other width is the ordinary FkServe on the dense publisher
PUBLISH_TAKES_M = True
_SHARED_Z_VALUE = os.environ.get("E294T_SHARED_Z", "0")
if _SHARED_Z_VALUE not in ("0", "1"):
    raise RuntimeError("E294T_SHARED_Z must be 0 or 1")
SHARED_Z = _SHARED_Z_VALUE == "1"
if SHARED_Z and (
    PH.FJ is not FJ
    or not isinstance(getattr(FJ, "ScoreWorkspace", None), type)
    or "z_owner" not in __import__("inspect").signature(PH.FkHead.__init__).parameters
):
    raise RuntimeError(
        "sharedz: the loaded fjoint / policy_heads do not provide ScoreWorkspace / FkHead(z_owner)"
    )
_SEL_SCRATCH_VALUE = os.environ.get("E294T_SELECTIVE_SCRATCH", "0")
if _SEL_SCRATCH_VALUE not in ("0", "1"):
    raise RuntimeError("E294T_SELECTIVE_SCRATCH must be 0 or 1")
SELECTIVE_SCRATCH = _SEL_SCRATCH_VALUE == "1"
if SELECTIVE_SCRATCH:
    import inspect as _insp, heads_cs as HCS, ajoint_ip as _AIP

    if (
        PK_CONTRACT != "rne-shared-cqc"
        or C512_HEADS
        or T_BUCKETS
        or GT_BUCKETS
        or not isinstance(getattr(HCS, "SelectiveScratch", None), type)
        or any(
            "scratch" not in _insp.signature(f).parameters
            for f in (
                HCS.W16Head.__init__,
                _AIP.AJointIP.__init__,
                APS.AJointIPStrided.__init__,
                PH.PkStrided.__init__,
            )
        )
    ):
        raise RuntimeError(
            "selscratch: CQC contract only, with the loaded heads_cs / ajoint_ip / ajoint_ps / policy_heads scratch overlay"
        )
if C512_HEADS:
    import exact_heads_fsel512 as EXF512

    if (
        EXF512.EXX is not EXX
        or EXF512.EXF.EXX is not EXX
        or not issubclass(EXF512.PkExactDirect6F512, EXX.PkExactDirect6)
        or EXF512.PkExactDirect6F512.__call__ is not EXF512.EXF.PkExactDirect6F.__call__
    ):
        raise RuntimeError(
            "C512 head does not bind the loaded exact_heads_xch / inherited __call__"
        )
if T_BUCKETS:
    import exact_heads_tmeta as EXT

    if (
        EXT.EXF512 is not EXF512
        or not issubclass(EXT.PkExactDirect6F512T, EXF512.PkExactDirect6F512)
        or EXT.PkExactDirect6F512T.__init__.__module__ != "exact_heads_tmeta"
        or EXT.PkExactDirect6F512T.__call__.__module__ != "exact_heads_tmeta"
    ):
        raise RuntimeError(
            "T head does not bind the loaded C512 module / its own constructor and call"
        )
if GT_BUCKETS:
    import exact_heads_gt as EXGT

    if (
        EXGT.EXT is not EXT
        or not issubclass(EXGT.PkExactDirect6F512TG, EXT.PkExactDirect6F512T)
        or EXGT.PkExactDirect6F512TG.__init__.__module__ != "exact_heads_gt"
        or EXGT.PkExactDirect6F512TG.__call__.__module__ != "exact_heads_gt"
    ):
        raise RuntimeError(
            "GT head does not bind the loaded T module / its own constructor and call"
        )
if CQ_BUCKETS:
    import own_tp4 as OT
    import own_heads as OH
    import exact_heads_gt as EXGTQ

    if (
        OH.EXGT is not EXGTQ
        or OH.PHM is not PH
        or OH.OWN is not OT
        or not issubclass(OH.GTOwn, EXGTQ.PkExactDirect6F512TG)
        or not issubclass(OH.FkOwn, PH.FkHead)
    ):
        raise RuntimeError(
            "cnq: own_heads does not bind the loaded exact_heads_gt / policy_heads / own_tp4"
        )
    if SUPPORT != ((32, 40, 48, 56, 64) + (CQ_BUCKETS if CQ_HEAD == "gt" else ())):
        raise RuntimeError(
            f"E294T_SUPPORT {SUPPORT}: {PK_CONTRACT} admits exactly N36 32..64"
            + (" plus 88 / 104" if CQ_HEAD == "gt" else "")
        )
if T_BUCKETS and SUPPORT != (32, 40, 48, 56, 64) + GT_BUCKETS:
    raise RuntimeError(
        f"E294T_SUPPORT {SUPPORT}: {PK_CONTRACT} admits exactly {(32, 40, 48, 56, 64) + GT_BUCKETS}"
    )
if RNE_SHARED:
    if (
        not SUPPORT
        or list(SUPPORT) != sorted(set(SUPPORT))
        or not set(SUPPORT)
        <= {32, 40, 48, 56, 64}
        | set(GT_BUCKETS)
        | (set(CQ_BUCKETS) if CQ_HEAD == "gt" else set())
    ):
        raise RuntimeError(
            f"E294T_SUPPORT {SUPPORT}: rne-shared admits a sorted non-empty subset of (32, 40, 48, 56, 64)"
        )
elif SUPPORT not in ((40, 48, 56, 64), (32, 40, 48, 56, 64)):
    raise RuntimeError(
        f"E294T_SUPPORT {SUPPORT}: admits exactly C (40, 48, 56, 64) or N (32, 40, 48, 56, 64) for P_k"
    )
M_SEL = max(SELECTED)
V, D, WORLD = 248320, 4096, 2
PITCH = (
    2 * FJ.KS
)  # tk: slots-only payload, int32 per rank row (2 KS = 64); was FJ.PITCH 68
_UNUSED_JOINT_PITCH = (
    FJ.PITCH
)  # int32 per rank row of both heads' payloads (2 KS + 4 = 68)
CARD, W_SHA256, weight_sha256 = B9.CARD, B9.W_SHA256, B9.weight_sha256
OWN, HEADS, CTX = {}, {}, {}
CQ = {}
RECORDS = dict(bank=None, heads=[], bind=None, startup=None)
KEYRING = dict(host=None, ev=None, i=0)


def dispatch(g):
    s = g._state
    return (
        "nccl"
        if s is None
        else (
            "uninit"
            if s is g._UNINIT
            else f"multimem(hidden_dim={s.hidden_dim}, max_tokens={s.max_token_num})"
        )
    )


def verify_shard(w_shard, model_path):
    from safetensors import safe_open
    from sglang.srt.distributed import (
        get_tensor_model_parallel_rank,
        get_tensor_model_parallel_world_size,
    )

    rank, world = (
        get_tensor_model_parallel_rank(),
        get_tensor_model_parallel_world_size(),
    )
    per = V // WORLD
    lo, hi = rank * per, (rank + 1) * per
    if (
        world != WORLD
        or tuple(w_shard.shape) != (per, D)
        or w_shard.dtype != torch.bfloat16
    ):
        raise RuntimeError(
            f"TP2 binding: world {world}, served head {tuple(w_shard.shape)} {w_shard.dtype}"
        )
    W = None
    for f in sorted(Path(model_path).glob("*.safetensors")):
        with safe_open(str(f), "pt", device="cpu") as s:
            if "lm_head.weight" in s.keys():
                W = s.get_tensor("lm_head.weight")
    if W is None or weight_sha256(W) != W_SHA256:
        raise RuntimeError("model files do not hold the qualified 9B head")
    if not torch.equal(W[lo:hi], w_shard.detach().cpu()):
        raise RuntimeError(
            f"served shard is not rows [{lo}, {hi}) of the qualified head"
        )
    return W, rank, world, per, lo, hi


def owners(device):
    if not OWN:
        assert not torch.cuda.is_current_stream_capturing(), (
            "owners created under capture"
        )
        OWN["pen"] = torch.zeros(
            (M_SEL, V // WORLD if CTX.get("arm") == "libc" else V),
            device=device,
            dtype=torch.float32,
        )
        OWN["temp"] = torch.full(
            (M_SEL, 1), CARD["temperature"], device=device, dtype=torch.float32
        )
        OWN["tks"] = torch.full(
            (M_SEL,), CARD["top_k"], device=device, dtype=torch.int32
        )
        OWN["tps"] = torch.full(
            (M_SEL,), CARD["top_p"], device=device, dtype=torch.float32
        )
        OWN["real"] = torch.zeros((), device=device, dtype=torch.int32)
        OWN["keys"] = torch.full(
            (M_SEL,), (1 << 62), device=device, dtype=torch.int64
        )  # warm-up keys (never a cohort key)
        OWN["zrow"] = torch.zeros(
            (1, V), device=device, dtype=torch.float32
        )  # absent-penalty source row
        OWN["guard"] = torch.zeros((), device=device, dtype=torch.int32)
        per = V // WORLD
        OWN["y"] = torch.zeros(
            (M_SEL, per), device=device, dtype=torch.bfloat16
        )  # F_joint shard logits (sequential buckets)
        if SHARED_Z:
            if CTX.get("arm") in ("ext", "libc"):
                raise RuntimeError(
                    f"E294T_SHARED_Z=1: arm {CTX.get('arm')!r} builds no full head"
                )
            CTX["z_owner"] = FJ.ScoreWorkspace(M_SEL, per, device, "tp2-forward-stream")
            OWN["z"] = CTX["z_owner"].buf  # counted in memory-on owner_bytes
        if SELECTIVE_SCRATCH:
            if CTX.get("arm") != "psr":
                raise RuntimeError(
                    f"E294T_SELECTIVE_SCRATCH=1: arm {CTX.get('arm')!r} builds no selective head"
                )
            CTX["sel_scratch"] = HCS.SelectiveScratch(
                max(SUPPORT), per, device, "tp2-forward-stream-selective"
            )
            OWN["sel_y"], OWN["sel_row"], OWN["sel_sc"] = (
                CTX["sel_scratch"].y_buf,
                CTX["sel_scratch"].row_buf,
                CTX["sel_scratch"].sc_buf,
            )  # owner_bytes
            CTX["sel_calls"] = (EXX.PkExactDirect6.__call__,) + (
                (OH.GTOwn.__call__,) if CQ_BUCKETS else ()
            )
        if CTX.get("arm") == "ext" or LP_EXT:
            OWN["fi_seed"] = torch.tensor(
                [ext_seed()], device=device, dtype=torch.int64
            )
            OWN["fi_off"] = torch.zeros((1,), device=device, dtype=torch.int64)
        if CTX.get("arm") == "psr":  # P_fast fallback shard logits: psr only
            OWN["y_fb"] = torch.zeros((M_SEL, per), device=device, dtype=torch.bfloat16)
        if CTX.get("arm") == "psr" and CQ_BUCKETS:
            OWN["pen_cq"] = torch.zeros(
                (max(CQ_BUCKETS), per), device=device, dtype=torch.float32
            )
    return OWN


def bind_tp2(w_shard, model_path, arm):
    """Once per rank after ModelRunner.initialize: served-shard verification, owners, (psr) the SR shard bank, the arm's gatherers
    and the readiness protocol over them."""
    if arm not in ("fzc", "psr", "ext", "libc"):
        raise RuntimeError(f"bind_tp2 for arm {arm!r}")
    from sglang.srt.distributed import get_tp_group
    from sglang.srt.distributed.device_communicators import triton_symm_mem_ag as SM

    t0 = time.time()
    W, rank, world, per, lo, hi = verify_shard(w_shard, model_path)
    bank = None
    if arm == "psr":  # P_fast's screening bank exists only in the psr lifetime
        Wdev = W.to(w_shard.device, torch.bfloat16).contiguous()
        del W
        if RNE_SHARED:
            _RB = B9.bank_for(Wdev)
            bank = tuple(_RB[k][lo:hi].contiguous() for k in ("qw", "wm", "af"))
            if CQ_BUCKETS:
                torch.cuda.synchronize()
                m0_ = torch.cuda.memory_allocated(Wdev.device)
                t_cq = time.time()
                idx_ = OT.owned_rows(V, WORLD, rank, "cyc128", device=Wdev.device)
                w_cq = Wdev.index_select(0, idx_).contiguous()
                bank_cq = (
                    tuple(
                        _RB[k].index_select(0, idx_).contiguous()
                        for k in ("qw", "wm", "af")
                    )
                    if CQ_HEAD == "gt"
                    else None
                )
                torch.cuda.synchronize()
                CQ.update(idx=idx_, w=w_cq, bank=bank_cq)
                CQ["rec"] = dict(
                    head=CQ_HEAD,
                    buckets=list(CQ_BUCKETS),
                    rows_sha256=OT.rows_digest(idx_),
                    owned_head=idx_[:3].tolist(),
                    owned_tail=idx_[-3:].tolist(),
                    w_bytes=w_cq.numel() * w_cq.element_size(),
                    bank_bytes=sum(t_.numel() * t_.element_size() for t_ in bank_cq)
                    if bank_cq
                    else 0,
                    owner_of_ok=bool(
                        (OT.owner_of(idx_, V, WORLD, "cyc128") == rank).all()
                    ),
                    af_slice_equal=bool(
                        torch.equal(B9.H.w_row_factor(bank_cq[1]), bank_cq[2])
                    )
                    if bank_cq
                    else None,
                    build_s=time.time() - t_cq,
                    allocated_before=m0_,
                    allocated_after=torch.cuda.memory_allocated(Wdev.device),
                )
                if not CQ["rec"]["owner_of_ok"] or CQ["rec"]["af_slice_equal"] is False:
                    raise RuntimeError(f"cnq: cyclic layout check failed {CQ['rec']}")
            rec = dict(
                rne_bank=B9.RECORDS["bank"],
                rows=[lo, hi],
                af_slice_equal=bool(torch.equal(B9.H.w_row_factor(bank[1]), bank[2])),
            )
            B9.BANK.clear()
            del _RB
            if not rec["af_slice_equal"]:
                raise RuntimeError("RNE bank row factor is not row-wise on this shard")
        else:
            bank, rec = AIP.build_shard_bank(Wdev, lo, hi)
        RECORDS["bank"] = rec
        del Wdev
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        if bank is not None and RNE_SHARED:
            bank = tuple(t_.clone() for t_ in bank)
            RECORDS["bank"]["compact_rank_rows"] = dict(
                rows=[lo, hi],
                storage_bytes=[t_.untyped_storage().nbytes() for t_ in bank],
                bytes=sum(t_.numel() * t_.element_size() for t_ in bank),
            )  # same values / order / contiguous layout
            torch.cuda.synchronize()
            torch.cuda.empty_cache()  # the full-vocabulary storage lost its last owner (the [lo:hi] views)
    else:
        del W
    maxtok = SM.recommended_max_tokens(include_prefill=False, floor=max(128, M_SEL))
    names = (
        (("fk", "pk", "pkfb", "thr") if RNE_SHARED else ("fk", "pk", "pkfb"))
        if arm == "psr"
        else (("ext",) if arm == "ext" else (() if arm == "libc" else ("fk",)))
    )
    if arm == "psr" and LP_EXT:
        names = names + ("ext",)
    if arm == "psr" and NATIVE3:
        names = names + ("nd",)
    ga = {
        k: SM.MultimemAllGatherer(
            max_tokens=(ND_ROWS if k == "nd" else maxtok),
            enabled=True,
            skip_entry_sync=False,
        )
        for k in names
    }
    CTX.update(
        rank=rank,
        world=world,
        lo=lo,
        hi=hi,
        bank=bank,
        ga=ga,
        w=w_shard,
        tp=get_tp_group(),
        arm=arm,
        per=per,
    )
    dev = w_shard.device
    owners(dev)
    # Priming uses the heads' exact wire layout: an int32 [M, PITCH] send buffer viewed as BF16 [M, 2 PITCH] = [M, 136] per rank
    # (fjoint / ajoint_ip: gather(self.send.view(torch.bfloat16))). MultimemAllGatherer._build sets the state's hidden_dim to the
    probe = torch.zeros((M_SEL, PITCH), device=dev, dtype=torch.int32).view(
        torch.bfloat16
    )
    if arm == "ext":
        probe = torch.zeros((M_SEL, per), device=dev, dtype=torch.bfloat16)
    probe_thr = torch.zeros(
        (M_SEL, 8), device=dev, dtype=torch.bfloat16
    )  # xch-live: ThresholdExchange's wire layout (gathered width 16)
    probe_ext = (
        torch.zeros((M_SEL, per), device=dev, dtype=torch.bfloat16)
        if (arm != "ext" and "ext" in names)
        else probe
    )
    probe_nd = (
        torch.zeros((ND_ROWS, 2 * per), device=dev, dtype=torch.bfloat16)
        if "nd" in names
        else None
    )
    marks = []

    def mark(name, state, **extra):
        marks.append([name, state, extra] if extra else [name, state])

    allv = SW.startup_barrier_and_dispatch(
        CTX["tp"].cpu_group,
        lambda: tuple(
            ga[k](
                probe_thr
                if k == "thr"
                else (probe_ext if k == "ext" else (probe_nd if k == "nd" else probe))
            )
            for k in names
        ),
        lambda: {k: dispatch(ga[k]) for k in names},
        mark,
    )
    del probe, probe_thr, probe_ext, probe_nd
    RECORDS["bind"] = dict(
        arm=arm,
        rank=rank,
        world=world,
        lo=lo,
        hi=hi,
        maxtok=maxtok,
        gatherers=list(names),
        bank_built=bank is not None,
        pk_contract=PK_CONTRACT if arm == "psr" else None,  # xch-live
        bind_s=time.time() - t0,
        memory_allocated=torch.cuda.memory_allocated(dev),
    )
    RECORDS["startup"] = dict(dispatch=allv, stages=marks)
    if SHARED_Z:
        zo = CTX["z_owner"]
        RECORDS["bind"]["shared_z"] = dict(
            label=zo.label,
            rows=zo.max_m,
            cols=zo.v,
            bytes=zo.buf.numel() * zo.buf.element_size(),
            ptr=zo.buf.data_ptr(),
        )
    if SELECTIVE_SCRATCH:
        so = CTX["sel_scratch"]
        RECORDS["bind"]["selective_scratch"] = dict(
            label=so.label,
            rows=so.max_m,
            cols=so.v,
            bytes={
                k: t_.numel() * t_.element_size()
                for k, t_ in (("y", so.y_buf), ("row", so.row_buf), ("sc", so.sc_buf))
            },
            ptr=dict(
                y=so.y_buf.data_ptr(),
                row=so.row_buf.data_ptr(),
                sc=so.sc_buf.data_ptr(),
            ),
        )
    if CQ:
        RECORDS["bind"]["cq"] = dict(
            CQ["rec"],
            publish_check=cq_publish_check(dev),
            allocated_after_bind=torch.cuda.memory_allocated(dev),
            max_allocated=torch.cuda.max_memory_allocated(dev),
        )
        if not RECORDS["bind"]["cq"]["publish_check"]["ok"]:
            raise RuntimeError(
                f"cnq: owned cyclic publisher check failed {RECORDS['bind']['cq']['publish_check']}"
            )
    if arm == "ext" or LP_EXT:
        off0 = int(OWN["fi_off"][0])
        RECORDS["bind"]["ext_fixture"] = ext_fixture(dev)
        RECORDS["bind"]["ext_rng"] = dict(
            seed=int(OWN["fi_seed"][0]),
            env_seed=os.environ.get("E294E_FI_SEED"),
            offset_initial=off0,
            offset_after_fixture=int(OWN["fi_off"][0]),
        )
        fx = RECORDS["bind"]["ext_fixture"]
        mine = dict(
            rng=RECORDS["bind"]["ext_rng"],
            fixture={
                k: fx.get(k) for k in ("served", "rejected_sign", "replay_draws", "ok")
            },
        )
        allv = [None] * world
        torch.distributed.all_gather_object(allv, mine, group=CTX["tp"].cpu_group)
        ok_, why_ = ext_rank_agreement(allv)
        RECORDS["bind"]["ext_rank_agreement"] = dict(ok=ok_, why=why_, ranks=allv)
        if not ok_:  # the same gathered list on every rank: all raise together
            raise RuntimeError(f"ext startup cross-rank agreement failed: {why_}")
    if arm == "libc":
        RECORDS["bind"]["libc_fixture"] = libc_fixture(dev)
        fx = RECORDS["bind"]["libc_fixture"]
        mine = dict(
            seed=fx.get("seed"),
            env_seed=os.environ.get("E294E_FI_SEED"),
            fixture={
                k: fx.get(k)
                for k in (
                    "served",
                    "rejected_sign",
                    "ids",
                    "draws",
                    "replay_draws",
                    "ok",
                    "topk_env",
                )
            },
        )
        allv = [None] * world
        torch.distributed.all_gather_object(allv, mine, group=CTX["tp"].cpu_group)
        why_ = [
            f"rank{i}: fixture not ok"
            for i, x in enumerate(allv)
            if not (x.get("fixture") or {}).get("ok")
        ]
        why_ += [
            f"rank{i}: seed {x.get('seed')!r} != env {x.get('env_seed')!r}"
            for i, x in enumerate(allv)
            if str(x.get("seed")) != str(x.get("env_seed"))
        ]
        why_ += [
            f"rank{i}: fixture differs from rank0"
            for i, x in enumerate(allv[1:], 1)
            if x.get("fixture") != allv[0].get("fixture")
        ]
        RECORDS["bind"]["libc_rank_agreement"] = dict(ok=not why_, why=why_, ranks=allv)
        if why_:  # the same gathered list on every rank: all raise together
            raise RuntimeError(f"libc startup cross-rank agreement failed: {why_}")
    return RECORDS["bind"]


def cq_publish_check(dev):
    r = 5
    per = V // WORLD
    mq = max(CQ_BUCKETS)
    src = (
        torch.arange(r * V, device=dev, dtype=torch.float32)
        .view(r, V)
        .remainder_(65521.0)
        .neg_()
    )
    dst = torch.full((mq, per), 7.0, device=dev, dtype=torch.float32)
    ts, td = (
        torch.linspace(0.5, 1.5, r, device=dev).view(r, 1),
        torch.zeros((mq, 1), device=dev),
    )
    ks, kd = (
        torch.arange(1, r + 1, device=dev, dtype=torch.int32),
        torch.zeros(mq, device=dev, dtype=torch.int32),
    )
    ps, pd = torch.linspace(0.5, 0.95, r, device=dev), torch.zeros(mq, device=dev)
    real = torch.zeros((), device=dev, dtype=torch.int32)
    OT.publish_owned(
        src,
        dst,
        ts,
        td[:r],
        ks,
        kd[:r],
        ps,
        pd[:r],
        real,
        r,
        CTX["rank"],
        WORLD,
        "cyc128",
    )
    torch.cuda.synchronize()
    ok1 = bool(
        torch.equal(dst[:r], src.index_select(1, CQ["idx"]))
        and torch.equal(td[:r], ts)
        and torch.equal(kd[:r], ks)
        and torch.equal(pd[:r], ps)
        and int(real) == r
        and bool((dst[r:] == 7.0).all())
    )
    OT.publish_owned(
        OWN["zrow"].expand(r, V),
        dst,
        ts,
        td[:r],
        ks,
        kd[:r],
        ps,
        pd[:r],
        real,
        r,
        CTX["rank"],
        WORLD,
        "cyc128",
    )
    torch.cuda.synchronize()
    ok2 = bool((dst[:r] == 0).all() and (dst[r:] == 7.0).all())
    advancing = None
    if os.environ.get("E294T_ADVANCING_KEYS") == "1":
        keys = torch.full((mq,), -1, device=dev, dtype=torch.int64)
        guard = torch.zeros((), device=dev, dtype=torch.int32)
        expected_keys = torch.arange(r, device=dev, dtype=torch.int64)
        advancing = {}
        base = (1 << 61) | (1 << 9)
        OT.publish_owned(
            src,
            dst,
            ts,
            td[:r],
            ks,
            kd[:r],
            ps,
            pd[:r],
            real,
            r,
            CTX["rank"],
            WORLD,
            "cyc128",
            keys=keys,
            guard=guard,
            key_base=base,
        )
        torch.cuda.synchronize()
        advancing["cyc128"] = bool(
            torch.equal(keys[:r], expected_keys + base)
            and bool((keys[r:] == -1).all())
            and int(guard) == 1
            and int(real) == r
            and torch.equal(dst[:r], src.index_select(1, CQ["idx"]))
        )
        guard.zero_()
        keys.fill_(-1)
        dense = torch.full((r + 1, V), 7.0, device=dev, dtype=torch.float32)
        base += 1 << 9
        PF.publish_dense(
            src,
            dense,
            ts,
            td[:r],
            ks,
            kd[:r],
            ps,
            pd[:r],
            real,
            r,
            keys=keys,
            guard=guard,
            key_base=base,
        )
        torch.cuda.synchronize()
        advancing["dense"] = bool(
            torch.equal(keys[:r], expected_keys + base)
            and bool((keys[r:] == -1).all())
            and int(guard) == 1
            and int(real) == r
            and torch.equal(dense[:r], src)
            and bool((dense[r:] == 7.0).all())
        )
        del dense
    del src, dst
    return dict(
        ok=ok1 and ok2 and (advancing is None or all(advancing.values())),
        owned_columns=ok1,
        absent_row=ok2,
        rows=r,
        rank=CTX["rank"],
        world=WORLD,
        dense_cols=V,
        owned_cols=per,
        fused_keys=advancing,
    )


def publish(r, pen, temps, tks, tps, keys, M=None, *, key_base=None, mode=None):
    if not 0 < r <= M_SEL:
        raise ValueError(f"publication of {r} rows outside (0, {M_SEL}]")
    src = OWN["zrow"].expand(r, V) if pen is None else pen
    if NATIVE3 and mode in ("P5", "G16"):
        if (
            not LP_EXT
            or key_base is not None
            or keys is not None
            or M is None
            or int(M) not in LP_SPLIT_W
        ):
            raise RuntimeError(
                "m16n: the native P5 / G16 publication is keyless and exists only at the split width"
            )
        OT.publish_owned(
            src,
            OWN["pen_cq"],
            temps.reshape(-1, 1)[:r],
            OWN["temp"][:r],
            tks.reshape(-1)[:r],
            OWN["tks"][:r],
            tps.reshape(-1)[:r],
            OWN["tps"][:r],
            OWN["real"],
            r,
            CTX["rank"],
            WORLD,
            "cyc128",
        )
        OWN["fi_off"].add_(EXT_OFFSET_STEP)
        NATIVE_PUB[mode] += 1  # the same advance as L's, before the chosen head graph
        return
    if mode == "L":
        if (
            not LP_EXT
            or key_base is not None
            or keys is not None
            or M is None
            or int(M) not in LP_SPLIT_W
        ):
            raise RuntimeError(
                "m16l: the L publication is keyless and exists only in the P5 / L split"
            )
        PF.publish_dense(
            src,
            OWN["pen"],
            temps.reshape(-1, 1)[:r],
            OWN["temp"][:r],
            tks.reshape(-1)[:r],
            OWN["tks"][:r],
            tps.reshape(-1)[:r],
            OWN["tps"][:r],
            OWN["real"],
            r,
        )
        OWN["fi_off"].add_(EXT_OFFSET_STEP)
        NATIVE_PUB["L"] += (
            1  # one fresh Philox offset per L draw; P5 keys / guard untouched
        )
        return
    if mode is not None:
        raise RuntimeError(f"m16l: unknown publication mode {mode!r}")
    key_args = {}
    if key_base is not None:
        if CTX["arm"] not in ("psr", "fzc") or keys is not None:
            raise RuntimeError(
                "advancing and request-stable publication paths cannot be mixed"
            )
        key_args = dict(keys=OWN["keys"], guard=OWN["guard"], key_base=key_base)
    if CTX["arm"] == "libc":
        OPUB.publish_owned(
            src,
            OWN["pen"],
            temps.reshape(-1, 1)[:r],
            OWN["temp"][:r],
            tks.reshape(-1)[:r],
            OWN["tks"][:r],
            tps.reshape(-1)[:r],
            OWN["tps"][:r],
            OWN["real"],
            r,
            CTX["rank"],
            WORLD,
            "contig",
        )
        return
    if CQ_BUCKETS:
        Mb = min(b_ for b_ in SELECTED if b_ >= r)
        if M is None or int(M) != Mb:
            raise RuntimeError(
                f"cnq: routed bucket {M} for {r} rows is not the publisher bucket {Mb}"
            )
    if CQ_BUCKETS and Mb in CQ_ROUTE:
        OT.publish_owned(
            src,
            OWN["pen_cq"],
            temps.reshape(-1, 1)[:r],
            OWN["temp"][:r],
            tks.reshape(-1)[:r],
            OWN["tks"][:r],
            tps.reshape(-1)[:r],
            OWN["tps"][:r],
            OWN["real"],
            r,
            CTX["rank"],
            WORLD,
            "cyc128",
            **key_args,
        )
    else:
        PF.publish_dense(
            src,
            OWN["pen"],
            temps.reshape(-1, 1)[:r],
            OWN["temp"][:r],
            tks.reshape(-1)[:r],
            OWN["tks"][:r],
            tps.reshape(-1)[:r],
            OWN["tps"][:r],
            OWN["real"],
            r,
            **key_args,
        )
    if key_args:
        return
    OWN["guard"].fill_(1)  # tk: arm the device domain guard for published steps
    if CTX["arm"] == "ext":
        OWN["fi_off"].add_(EXT_OFFSET_STEP)
        return
    if KEYRING["host"] is None:
        KEYRING["host"] = [
            torch.empty(M_SEL, dtype=torch.int64, pin_memory=True) for _ in range(4)
        ]
        KEYRING["ev"] = [None] * 4
    j = KEYRING["i"] % 4
    KEYRING["i"] += 1
    if KEYRING["ev"][j] is not None:
        KEYRING["ev"][j].synchronize()
    hb = KEYRING["host"][j]
    hb[:r].copy_(torch.tensor(keys, dtype=torch.int64))
    OWN["keys"][:r].copy_(hb[:r], non_blocking=True)
    ev = torch.cuda.Event()
    ev.record()
    KEYRING["ev"][j] = ev


class FkServe:
    """F_joint at bucket m: canonical shard GEMM into the shared y owner, then FJointHead on the owners' rows [:m]."""

    kind = "F_k"

    def __init__(self, w, m):
        c = CTX
        self.m, self.w = m, w
        self.fj = PH.FkHead(
            m,
            c["lo"],
            c["hi"],
            c["world"],
            c["ga"]["fk"],
            w.device,
            z_owner=c.get("z_owner"),
        )
        self.g = TG.Guard(
            m, w.device, fallback=False
        )  # tk: fused guard owns the sticky out-of-domain and call counts
        self.ovf, self.calls = self.g.ovf, self.g.calls
        self.rows = torch.arange(m, device=w.device)
        self.y = OWN["y"][:m]
        self.pen_v = OWN["pen"][:m, c["lo"] : c["hi"]]
        self.real = OWN["real"]
        self.config = f"F_k/{self.fj.config}/tp2"

    def __call__(self, h):
        m = self.m
        SW.mm_canonical(h, self.w, self.y)
        o = self.fj(
            self.y,
            self.pen_v,
            OWN["temp"][:m],
            OWN["tks"][:m],
            OWN["tps"][:m],
            OWN["keys"][:m],
        )
        tok = o[0]
        self.g(
            o[1], o[2], self.real, OWN["guard"]
        )  # tk: fused guard + _assert_async before the payload is consumed
        return tok

    def warm(self, h):
        pass

    def counters(self):
        return dict(calls=self.calls, ovf=self.ovf)

    def buffers(self):
        return {}


class PkServe:
    kind = "P_k"

    def __init__(self, w, m):
        c = CTX
        if c.get("bank") is None:
            raise RuntimeError("P_fast without the psr SR shard bank")
        self.m, self.w, self.h = m, w, None
        pen_v = OWN["pen"][:m, c["lo"] : c["hi"]]
        if RNE_SHARED:
            if m in GT_BUCKETS:
                a1p = EXGT.PkExactDirect6F512TG(
                    m,
                    c["lo"],
                    c["hi"],
                    c["world"],
                    w,
                    c["bank"],
                    OWN["real"],
                    c["ga"]["pk"],
                    c["ga"]["thr"],
                    w.device,
                    pen_v,
                    threshold="shared",
                    temp_owner=OWN["temp"][:m],
                )
                if (
                    type(a1p) is not EXGT.PkExactDirect6F512TG
                    or a1p.temp_owner.data_ptr() != OWN["temp"].data_ptr()
                    or not re.search(
                        r"/floor_select_cap512/tmeta\+tbind/grouped_direct_balanced_G\d+$",
                        a1p.config,
                    )
                ):
                    raise RuntimeError(
                        f"gtserve: GT class / temp owner / config identity failed at M{m}: {a1p.config}"
                    )
            elif m in T_BUCKETS:
                a1p = EXT.PkExactDirect6F512T(
                    m,
                    c["lo"],
                    c["hi"],
                    c["world"],
                    w,
                    c["bank"],
                    OWN["real"],
                    c["ga"]["pk"],
                    c["ga"]["thr"],
                    w.device,
                    pen_v,
                    threshold="shared",
                    temp_owner=OWN["temp"][:m],
                )
                if a1p.temp_owner.data_ptr() != OWN[
                    "temp"
                ].data_ptr() or not a1p.config.endswith("/tmeta+tbind"):
                    raise RuntimeError(
                        "qmatch: T temp owner is not the published OWN temp, or T config lacks tmeta+tbind"
                    )
            else:
                HC = EXF512.PkExactDirect6F512 if C512_HEADS else EXX.PkExactDirect6
                a1p = HC(
                    m,
                    c["lo"],
                    c["hi"],
                    c["world"],
                    w,
                    c["bank"],
                    OWN["real"],
                    c["ga"]["pk"],
                    c["ga"]["thr"],
                    w.device,
                    pen_v,
                    threshold="shared",
                    **({"scratch": c["sel_scratch"]} if SELECTIVE_SCRATCH else {}),
                )
        else:
            a1p = EXH.PkExactDirect6(
                m,
                c["lo"],
                c["hi"],
                c["world"],
                w,
                c["bank"],
                OWN["real"],
                c["ga"]["pk"],
                None,
                w.device,
                pen_v,
                threshold="local",
            )
        y_fb = OWN["y_fb"][:m]
        self.head = FH.FastHead(
            a1p,
            PH.FkHead(
                m,
                c["lo"],
                c["hi"],
                c["world"],
                c["ga"]["pkfb"],
                w.device,
                z_owner=c.get("z_owner"),
            ),
            (lambda: SW.mm_canonical(self.h, self.w, y_fb)),
            y_fb,
            pen_v,
            w.device,
        )
        self.g = TG.Guard(
            m, w.device, fallback=True
        )  # tk: final outcome after the F_k fallback
        self.ovf, self.calls = self.g.ovf, self.g.calls
        self.rows = torch.arange(m, device=w.device)
        self.real = OWN["real"]
        self.config = self.head.config + "/tp2"

    def __call__(self, h):
        m = self.m
        self.h = h
        tok = self.head(
            h,
            OWN["pen"][:m],
            OWN["temp"][:m],
            OWN["tks"][:m],
            OWN["tps"][:m],
            OWN["keys"][:m],
        )
        a, fb = (
            self.head.a1p,
            self.head.fj,
        )  # tk: final outcome = P_k certificate, else the F_k fallback's
        self.g(
            a.out["cert"], None, self.real, OWN["guard"], fb.out["cert"], fb.out["ovf"]
        )  # tk: fused guard + _assert_async
        return tok

    def warm(self, h):
        m = self.m
        self.h = h
        self.head.warm(OWN["temp"][:m], OWN["tks"][:m], OWN["tps"][:m], OWN["keys"][:m])

    def counters(self):
        """reduce_j's field names: calls, if2 (full fallback firings; this head has no IF1 stage), err (the initial pass's recovery
        ERR flag, never reset after warm-up)."""
        return dict(
            calls=self.calls,
            if2=self.head.cnt[2],
            err=self.head.rec.err,
            ovf=self.ovf,
            body_err=self.head.a1p.wj.b.err,  # xch-live: the D6 body's sticky ERR (read_oa_b64 gates err and body_err)
            **({"selovf": self.head.a1p.fsel.ovf} if C512_HEADS else {}),
        )
        # per-query overflow flags as written by the LAST call at this bucket; read only at the existing idle snapshots: a last-call
        # snapshot, not a recovery frequency (no added GPU work or host probe)

    def buffers(self):
        return {}


EXT_OFFSET_STEP = (
    (M_SEL * V + 3) // 4
) * 4  # >= the per-call Philox draw of any FlashInfer sampling path here
_EXT_FN = {}


def _ext_prep_src(g, p, t):
    return (g.float() + p) / t


def ext_prep(g, p, t):
    if "prep" not in _EXT_FN:
        _EXT_FN["prep"] = torch.compile(_ext_prep_src, fullgraph=True, dynamic=True)
    return _EXT_FN["prep"](g, p, t)


def ext_sample(z, k=20):
    # E: FlashInfer top_k_top_p_sampling_from_logits (int k, p 0.95 = the eligible card, top_k_first); FlashInfer's documented device
    # seed / offset tensors keep its own Philox fresh under CUDA graphs (the offset advances at every publication)
    from flashinfer.sampling import top_k_top_p_sampling_from_logits

    return top_k_top_p_sampling_from_logits(
        z,
        k,
        CARD["top_p"],
        filter_apply_order="top_k_first",
        seed=OWN["fi_seed"],
        offset=OWN["fi_off"],
    )


def ext_seed():
    # before model-runner startup; torch's default CUDA generator is not yet TP-synchronized at binding (tp_worker 390-401)
    s = os.environ.get("E294E_FI_SEED")
    if s is None or not s.isdigit():
        raise RuntimeError(
            f"E294E_FI_SEED {s!r}: ext needs the configured TP-common seed"
        )
    return int(s)


def ext_rank_agreement(allv):
    why = []
    if not allv or any(
        not isinstance(x, dict)
        or not isinstance(x.get("rng"), dict)
        or not isinstance(x.get("fixture"), dict)
        for x in allv
    ):
        return False, ["missing or malformed rank record"]
    for i, x in enumerate(allv):
        rg, fx = x["rng"], x["fixture"]
        if fx.get("ok") is not True:
            why.append(f"rank{i}: fixture not ok")
        if not (
            isinstance(rg.get("seed"), int)
            and str(rg.get("env_seed")) == str(rg.get("seed"))
        ):
            why.append(
                f"rank{i}: seed {rg.get('seed')!r} is not the configured env seed {rg.get('env_seed')!r}"
            )
        if not fx.get("replay_draws"):
            why.append(f"rank{i}: no captured-replay draws")
    r0 = allv[0]
    for i, x in enumerate(allv[1:], 1):
        for k in ("seed", "offset_initial", "offset_after_fixture"):
            if x["rng"].get(k) != r0["rng"].get(k):
                why.append(
                    f"rank{i}: {k} {x['rng'].get(k)!r} != rank0 {r0['rng'].get(k)!r}"
                )
        for k in ("served", "rejected_sign", "replay_draws"):
            if x["fixture"].get(k) != r0["fixture"].get(k):
                why.append(f"rank{i}: fixture {k} differs from rank0")
    return not why, why


def ext_fixture(device):
    import torch._dynamo.utils as DU

    r = {}
    try:
        g0 = int(DU.counters.get("stats", {}).get("unique_graphs", 0))
        zr = torch.full((1, 1024), -1.0e4, device=device, dtype=torch.bfloat16)
        zr[0, 0] = 2.0
        zr[0, 1] = 1.0
        pr = torch.zeros(1, 1024, device=device)
        pr[0, 0] = -1.5
        one = torch.ones(1, 1, device=device)
        r["served"] = int(ext_sample(ext_prep(zr, pr, one), 1)[0])
        r["rejected_sign"] = int(ext_sample(ext_prep(zr, -pr, one), 1)[0])
        r["dynamo_unique_graphs_added"] = (
            int(DU.counters.get("stats", {}).get("unique_graphs", 0)) - g0
        )
        zt = torch.full((64, 1024), -1.0e4, device=device, dtype=torch.bfloat16)
        zt[:, 0] = 1.0
        zt[:, 1] = 1.0
        z0 = torch.zeros(64, 1024, device=device)
        t1 = torch.ones(64, 1, device=device)
        out = ext_sample(ext_prep(zt, z0, t1))
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = ext_sample(ext_prep(zt, z0, t1))
        seen = []
        for _ in range(4):
            OWN["fi_off"].add_(EXT_OFFSET_STEP)
            g.replay()
            torch.cuda.synchronize()
            seen.append(out.tolist())
        r["replay_distinct_draws"] = len({tuple(x) for x in seen})
        r["replay_tokens_in_tie"] = all(v in (0, 1) for x in seen for v in x)
        r["replay_draws"] = seen
        r["ok"] = bool(
            r["served"] == 1
            and r["rejected_sign"] == 0
            and r["replay_distinct_draws"] > 1
            and r["replay_tokens_in_tie"]
        )
        del g
    except Exception as e:
        r.update(ok=False, error=repr(e)[:300])
    return r


class ExtServe:
    """E at bucket m: canonical shard GEMM into the shared y owner, the arm's own full-logit gatherer, compiled (FP32 + offset) / T and
    the FlashInfer k-first sampler on all m physical rows (padded rows' tokens are discarded by the plugin, as for F and N)."""

    kind = "E_l"

    def __init__(self, w, m):
        c = CTX
        self.m, self.w = m, w
        self.ga = c["ga"]["ext"]
        self.y = OWN["y"][:m]
        self.pen = OWN["pen"][:m]
        self.real = OWN["real"]
        self.calls = torch.zeros((), device=w.device, dtype=torch.int64)
        self.config = "E_l/mm_canonical+multimem_bf16_gather+compiled_fp32_offset_T+FI_top_k_top_p_from_logits_k20_p0.95_top_k_first_devseed/tp2"

    def __call__(self, h):
        m = self.m
        SW.mm_canonical(h, self.w, self.y)
        z = ext_prep(self.ga(self.y), self.pen, OWN["temp"][:m])
        if NATIVE3 and m in LP_SPLIT_W and torch.cuda.is_current_stream_capturing():
            self.z_graph = z  # The replayed graph owns this storage. Eager pairing calls leave it bound.
        tok = ext_sample(z)
        self.calls.add_(1)
        return tok

    def warm(self, h):
        pass

    def counters(self):
        return dict(calls=self.calls)

    def buffers(self):
        return {}


_LIBC = {}


def _libc_modules():
    if not _LIBC:
        import flashinfer as FI_LIB
        import fs_pen.tl_fused_mm_topk as FSP

        if os.environ.get("FLASHINFER_TOPK_ALGO") is not None:
            raise RuntimeError(
                "libc: FLASHINFER_TOPK_ALGO must be unset (default public dispatch)"
            )
        _LIBC.update(
            top_k=FI_LIB.top_k,
            merge=FSP._topk_merge_and_sample,
            fsp_file=FSP.__file__,
            fi_file=FI_LIB.__file__,
        )
    return _LIBC


def libc_fixture(device):
    r = dict(topk_env=os.environ.get("FLASHINFER_TOPK_ALGO"))
    try:
        L = _libc_modules()
        seed = int(os.environ["E294E_FI_SEED"])
        r["seed"] = seed
        zr = torch.full((1, 1024), -1.0e4, device=device, dtype=torch.bfloat16)
        zr[0, 0] = 2.0
        zr[0, 1] = 1.0
        pr = torch.zeros(1, 1024, device=device)
        pr[0, 0] = -1.5
        one = torch.ones(1, 1, device=device)
        r["served"] = int(
            L["top_k"](ext_prep(zr, pr, one), 1, dsa_graph_safe=True)[1].view(-1)[0]
        )
        r["rejected_sign"] = int(
            L["top_k"](ext_prep(zr, -pr, one), 1, dsa_graph_safe=True)[1].view(-1)[0]
        )
        tp, world, lo = CTX["tp"], CTX["world"], CTX["lo"]
        zl = torch.full((1, 256), -1.0e4, device=device)
        zl[0, :20] = torch.arange(20, device=device, dtype=torch.float32) + 100.0 * (
            1 + CTX["rank"]
        )
        lv, li = L["top_k"](zl, 20, dsa_graph_safe=True)
        av = tp.all_gather(lv.contiguous(), dim=0)
        ai = tp.all_gather((li + lo).contiguous(), dim=0)
        torch.cuda.manual_seed(seed)
        tok = int(
            L["merge"](
                av.view(world, 1, 20), ai.view(world, 1, 20), 20, CARD["top_p"], 1
            ).view(-1)[0]
        )
        r["ids"] = dict(
            token=tok,
            in_last_rank_shard=bool(
                (world - 1) * CTX["per"] <= tok < (world - 1) * CTX["per"] + 20
            ),
        )
        zt = torch.full((64, 1, 20), -1.0e4, device=device)
        zt[:, 0, 0] = 1.0
        zt[:, 0, 1] = 1.0
        it = (
            torch.arange(20, device=device, dtype=torch.int64)
            .view(1, 1, 20)
            .expand(64, 1, 20)
            .contiguous()
        )
        torch.cuda.manual_seed(seed)
        draws = []
        for _ in range(4):
            draws.append(
                L["merge"](
                    zt.view(1, 64, 20).expand(world, 64, 20).contiguous(),
                    it.view(1, 64, 20).expand(world, 64, 20).contiguous(),
                    20,
                    CARD["top_p"],
                    1,
                )
                .view(-1)
                .tolist()
            )
        r["draws"] = draws
        r["distinct_draws"] = len({tuple(x) for x in draws})
        r["draws_in_tie"] = all(v in (0, 1) for x in draws for v in x)
        # replays must advance the generator (distinct draws) and stay in the tie; the caller compares the replay draws across ranks
        zt3 = zt.view(1, 64, 20).expand(world, 64, 20).contiguous()
        it3 = it.view(1, 64, 20).expand(world, 64, 20).contiguous()
        for _ in range(3):
            out = L["merge"](zt3, it3, 20, CARD["top_p"], 1)
        torch.cuda.synchronize()
        torch.cuda.manual_seed(seed)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = L["merge"](zt3, it3, 20, CARD["top_p"], 1)
        seen = []
        for _ in range(4):
            g.replay()
            torch.cuda.synchronize()
            seen.append(out.view(-1).tolist())
        r["replay_draws"] = seen
        r["replay_distinct_draws"] = len({tuple(x) for x in seen})
        r["replay_in_tie"] = all(v in (0, 1) for x in seen for v in x)
        del g
        r["ok"] = bool(
            r["served"] == 1
            and r["rejected_sign"] == 0
            and r["ids"]["in_last_rank_shard"]
            and r["distinct_draws"] > 1
            and r["draws_in_tie"]
            and r["replay_distinct_draws"] > 1
            and r["replay_in_tie"]
            and r["topk_env"] is None
        )
    except Exception as e:
        r.update(ok=False, error=repr(e)[:300])
    return r


class LibcServe:
    kind = "L_c"

    def __init__(self, w, m):
        c = CTX
        self.m, self.w, self.tp, self.world, self.lo = (
            m,
            w,
            c["tp"],
            c["world"],
            c["lo"],
        )
        self.y = OWN["y"][:m]
        self.pen = OWN["pen"][:m]  # LIBC owns only this rank's contiguous columns.
        self.real = OWN["real"]
        self.calls = torch.zeros((), device=w.device, dtype=torch.int64)
        self.L = _libc_modules()
        self.config = "L_c/mm_canonical+compiled_fp32_offset_T(shard)+flashinfer.top_k(20,dsa_graph_safe)+lo+tp.all_gather(f32,i64)+fs_pen._topk_merge_and_sample(20,0.95,1)/tp2"

    def __call__(self, h):
        m = self.m
        SW.mm_canonical(h, self.w, self.y)
        z = ext_prep(self.y, self.pen, OWN["temp"][:m])
        lv, li = self.L["top_k"](z, CARD["top_k"], dsa_graph_safe=True)
        av = self.tp.all_gather(lv.contiguous(), dim=0)
        ai = self.tp.all_gather((li + self.lo).contiguous(), dim=0)
        tok = self.L["merge"](
            av.view(self.world, m, CARD["top_k"]),
            ai.view(self.world, m, CARD["top_k"]),
            CARD["top_k"],
            CARD["top_p"],
            1,
        ).view(-1)
        self.calls.add_(1)
        return tok

    def warm(self, h):
        pass

    def counters(self):
        return dict(calls=self.calls)

    def buffers(self):
        return {}


def cq_g(m):
    nt = -(-m // 32)
    return (148 // nt) * nt


class CqServe:
    kind = "P_k"

    def __init__(self, w, m):
        c = CTX
        if CQ_HEAD != "gt" or m not in CQ_ROUTE or CQ.get("bank") is None:
            raise RuntimeError(
                f"cnq: CqServe at M{m} without the cq contract / cyclic bank"
            )
        self.m, self.w, self.h = m, w, None
        pen_v = OWN["pen_cq"][:m]
        a1p = OH.GTOwn(
            m,
            c["lo"],
            c["hi"],
            c["world"],
            CQ["w"],
            CQ["bank"],
            OWN["real"],
            c["ga"]["pk"],
            c["ga"]["thr"],
            w.device,
            pen_v,
            threshold="shared",
            temp_owner=OWN["temp"][:m],
            own_rank=c["rank"],
            layout="cyc128",
            cert="quota5",
            **({"scratch": c["sel_scratch"]} if SELECTIVE_SCRATCH else {}),
        )
        if (
            type(a1p) is not OH.GTOwn
            or a1p.temp_owner.data_ptr() != OWN["temp"].data_ptr()
            or a1p.pstride != V // WORLD
            or not a1p.config.endswith(
                f"/floor_select_cap512/tmeta+tbind/grouped_direct_balanced_G{cq_g(m)}/own=cyc128/cert=quota5"
            )
            or "thr-shared" not in a1p.config
        ):
            raise RuntimeError(
                f"cnq: GTOwn class / temp owner / pitch / config identity failed at M{m}: {a1p.config}"
            )
        self.n96 = None
        if m in CQ_N96:
            b_ = a1p.body
            old_ = b_.producer
            if (
                a1p.wj.b is not b_
                or type(old_) is not B9.H.WProducer
                or old_.out is not b_.y
                or old_.name != CQ_N128_NAME
            ):
                raise RuntimeError(
                    f"cq96: GTOwn body / producer at M{m} is not the frozen N128 AJointIP construction ({getattr(old_, 'name', None)})"
                )
            tk_ = B9.toolkit()
            new_ = B9.H.WProducer(
                tk_["mig"],
                tk_["cutlass"],
                tk_["cute"],
                tk_["fd"],
                CQ_N96_CFG,
                old_.qw,
                b_.y,
                m,
            )
            if (
                new_.name != CQ_N96_NAME
                or new_.qw is not old_.qw
                or new_.out is not b_.y
            ):
                raise RuntimeError(
                    f"cq96: the N96 producer at M{m} is not bound to the same bank and body output"
                )
            b_.producer = new_
            self.n96 = dict(frozen=old_.name, bound=new_.name)
            del old_, new_  # the never-called N128 object is dropped: no added lifetime
        self.bound_live = BLIVE.bind_served(a1p) if m in (72, 80) + LOWP5 else None
        y_fb = OWN["y_fb"][:m]
        self.head = FH.FastHead(
            a1p,
            OH.FkOwn(
                m,
                c["lo"],
                c["hi"],
                c["world"],
                c["ga"]["pkfb"],
                w.device,
                own_rank=c["rank"],
                layout="cyc128",
                z_owner=c.get("z_owner"),
            ),
            (lambda: SW.mm_canonical(self.h, CQ["w"], y_fb)),
            y_fb,
            pen_v,
            w.device,
        )
        self.g = TG.Guard(m, w.device, fallback=True)
        self.ovf, self.calls = self.g.ovf, self.g.calls
        self.rows = torch.arange(m, device=w.device)
        self.real = OWN["real"]
        self.config = (
            self.head.config
            + ("/w=n96" if self.n96 else "")
            + ("/bound=live" if self.bound_live else "")
            + "/tp2"
        )
        self.native = NATIVE3 and m in LP_SPLIT_W
        if self.native:
            import native_owned as NO_, native_heads as NH_, flashinfer.sampling as FSMP_, flashinfer.topk as FTK_

            self.NH, self.FSMP = NH_, FSMP_
            self.tail = NO_.make_tail(
                m,
                c["world"],
                V // WORLD,
                c["ga"]["nd"],
                ext_prep,
                FTK_.top_k,
                CF.run_if,
                w.device,
            )
            self.tok = torch.zeros(m, device=w.device, dtype=torch.int64)
            self.config = self.config + QL99.NATIVE_TAIL

    def __call__(self, h):
        m = self.m
        self.h = h
        if self.native:
            self.NH.p5_native(
                self.head.a1p,
                h,
                None,
                OWN["temp"][:m],
                OWN["tks"][:m],
                OWN["tps"][:m],
                None,
                self.tail,
                OWN["y_fb"][:m],
                OWN["pen_cq"][:m],
                self.head.gemm,
                self.FSMP,
                OWN["fi_seed"],
                OWN["fi_off"],
                self.tok,
            )
            self.calls.add_(1)
            return self.tok
        tok = self.head(
            h,
            OWN["pen_cq"][:m],
            OWN["temp"][:m],
            OWN["tks"][:m],
            OWN["tps"][:m],
            OWN["keys"][:m],
        )
        a, fb = self.head.a1p, self.head.fj
        self.g(
            a.out["cert"], None, self.real, OWN["guard"], fb.out["cert"], fb.out["ovf"]
        )
        return tok

    def warm(self, h):
        m = self.m
        self.h = h
        if self.native:
            self.tail.dense_body(
                OWN["y_fb"][:m],
                OWN["pen_cq"][:m],
                OWN["temp"][:m],
                OWN["real"],
                self.head.gemm,
            )
            torch.cuda.synchronize()
            self.tail.dense_calls.zero_()
            self.tail.fix.zero_()
            return
        self.head.warm(OWN["temp"][:m], OWN["tks"][:m], OWN["tps"][:m], OWN["keys"][:m])

    def counters(self):
        if self.native:
            return dict(
                calls=self.calls,
                dense_calls=self.tail.dense_calls,
                body_err=self.head.a1p.wj.b.err,
                selovf=self.head.a1p.fsel.ovf,
            )
        return dict(
            calls=self.calls,
            if2=self.head.cnt[2],
            err=self.head.rec.err,
            ovf=self.ovf,
            body_err=self.head.a1p.wj.b.err,
            selovf=self.head.a1p.fsel.ovf,
        )

    def buffers(self):
        return {}


class FcqServe:
    kind = "F_k"

    def __init__(self, w, m):
        c = CTX
        if CQ_HEAD != "full" or m not in CQ_BUCKETS or CQ.get("w") is None:
            raise RuntimeError(
                f"cnq: FcqServe at M{m} without the cqf contract / cyclic W"
            )
        self.m, self.w = m, w
        self.fj = OH.FkOwn(
            m,
            c["lo"],
            c["hi"],
            c["world"],
            c["ga"]["fk"],
            w.device,
            own_rank=c["rank"],
            layout="cyc128",
            z_owner=c.get("z_owner"),
        )
        if type(self.fj) is not OH.FkOwn or not self.fj.config.endswith("/own=cyc128"):
            raise RuntimeError(
                f"cnq: FkOwn class / config identity failed at M{m}: {self.fj.config}"
            )
        self.g = TG.Guard(m, w.device, fallback=False)
        self.ovf, self.calls = self.g.ovf, self.g.calls
        self.rows = torch.arange(m, device=w.device)
        self.y = OWN["y"][:m]
        self.pen_v = OWN["pen_cq"][:m]
        self.real = OWN["real"]
        self.config = f"F_k/{self.fj.config}/tp2"

    def __call__(self, h):
        m = self.m
        SW.mm_canonical(h, CQ["w"], self.y)
        o = self.fj(
            self.y,
            self.pen_v,
            OWN["temp"][:m],
            OWN["tks"][:m],
            OWN["tps"][:m],
            OWN["keys"][:m],
        )
        tok = o[0]
        self.g(o[1], o[2], self.real, OWN["guard"])
        return tok

    def warm(self, h):
        pass

    def counters(self):
        return dict(calls=self.calls, ovf=self.ovf)

    def buffers(self):
        return {}


class GfServe:
    kind = "G_k"

    def __init__(self, w, m):
        c = CTX
        if m not in LOWP5 or CQ_HEAD != "gt" or CQ.get("w") is None:
            raise RuntimeError(
                f"lowp5: GfServe at M{m} outside the plan {LOWP5} or without the cqc cyclic W"
            )
        import grouped_full16 as GF

        self.m, self.w, self.proj = m, w, LOWP5_PROJ[m]
        self.fj = GF.FkOwn(
            m,
            c["lo"],
            c["hi"],
            c["world"],
            c["ga"]["fk"],
            w.device,
            own_rank=c["rank"],
            layout="cyc128",
            grouped_select=True,
            group_width=16,
            z_owner=c.get("z_owner"),
        )
        if (
            type(self.fj) is not GF.FkOwn
            or self.fj.grouped_select is None
            or self.fj.grouped_select.group_width != 16
            or not self.fj.config.endswith("/own=cyc128")
            or GF.OWN is not OT
            or GF.PHM is not PH
        ):
            raise RuntimeError(
                f"lowp5: grouped full class / width / binding identity failed at M{m}: {self.fj.config}"
            )
        self.y = OWN["y"][:m]
        if self.proj == "deepgemm":
            import deep_gemm as DG

            self.gemm = lambda h_, DG=DG: DG.bf16_gemm_nt(h_, CQ["w"], self.y)
        else:
            self.gemm = lambda h_: SW.mm_canonical(h_, CQ["w"], self.y)
        self.g = TG.Guard(m, w.device, fallback=False)
        self.ovf, self.calls = self.g.ovf, self.g.calls
        self.rows = torch.arange(m, device=w.device)
        self.pen_v = OWN["pen_cq"][:m]
        self.real = OWN["real"]
        self.config = f"G16_k/{self.fj.config}/proj={self.proj}/tp2"
        self.native = NATIVE3 and m in LP_SPLIT_W
        if self.native:
            if QL99.PROJECTION.get(m) != self.proj:
                raise RuntimeError(
                    f"M{m} grouped full no longer uses its paid projection"
                )
            if self.proj == "deepgemm":
                self.native_dg = M24.verify_deepgemm(DG)
                if self.native_dg["runtime_tuning"] != QL99.DG_TUNING:
                    raise RuntimeError(
                        f"M{m} grouped full differs from the paid DeepGEMM settings"
                    )
            import native_owned as NO_, native_heads as NH_, flashinfer.sampling as FSMP_, flashinfer.topk as FTK_

            self.NH, self.FSMP = NH_, FSMP_
            self.tail = NO_.make_tail(
                m,
                c["world"],
                V // WORLD,
                c["ga"]["nd"],
                ext_prep,
                FTK_.top_k,
                CF.run_if,
                w.device,
            )
            self.tok = torch.zeros(m, device=w.device, dtype=torch.int64)
            self.config = self.config + QL99.NATIVE_TAIL
            from cn24_deepselect import PROVIDER, WIDTHS
            from signed_control import Control

            if m in WIDTHS:
                self.external = Control(
                    m, V // WORLD, w.device, c["rank"], c["world"], c["ga"]["fk"]
                )
                self.config = self.config.replace("/tp2/", f"/{PROVIDER}/tp2/", 1)

    def __call__(self, h):
        m = self.m
        if getattr(self, "external", None) is not None:
            from cn24_deepselect import call
            import deep_gemm as DG

            return call(self, h, CQ["w"], DG, OWN)
        self.gemm(h)
        if self.native:
            self.NH.g16c_native(
                self.fj,
                self.y,
                self.pen_v,
                OWN["temp"][:m],
                OWN["tks"][:m],
                OWN["tps"][:m],
                None,
                self.tail,
                self.real,
                self.pen_v,
                self.FSMP,
                OWN["fi_seed"],
                OWN["fi_off"],
                self.tok,
            )
            self.calls.add_(1)
            return self.tok
        o = self.fj(
            self.y,
            self.pen_v,
            OWN["temp"][:m],
            OWN["tks"][:m],
            OWN["tps"][:m],
            OWN["keys"][:m],
        )
        self.g(o[1], o[2], self.real, OWN["guard"])
        return o[0]

    def warm(self, h):
        if self.native:
            scores = (
                self.external.owner
                if getattr(self, "external", None) is not None
                else self.y
            )
            self.tail.dense_body(
                scores, self.pen_v, OWN["temp"][: self.m], self.real, None
            )
            torch.cuda.synchronize()
            self.tail.dense_calls.zero_()
            self.tail.fix.zero_()

    def counters(self):
        if self.native:
            return dict(calls=self.calls, dense_calls=self.tail.dense_calls)
        return dict(calls=self.calls, ovf=self.ovf)

    def buffers(self):
        return {}


def assign(M, step_id):
    if LP_FIXED is not None:
        v = LP_FIXED
    elif NATIVE3:
        v = LP_LABELS[
            int.from_bytes(
                _hl.blake2b(f"{LP_SEED}:{step_id}".encode(), digest_size=8).digest(),
                "little",
            )
            % 3
        ]
    else:
        v = LP_LABELS[
            _hl.blake2b(f"{LP_SEED}:{step_id}".encode(), digest_size=1).digest()[0] & 1
        ]
    return v, (v if M in LP_SPLIT_W else "ord")


def selective_scratch_check(obj, m):
    sc = CTX["sel_scratch"]
    a = obj.head.a1p
    b = a.wj.b
    ca = a.wj.ca
    v = sc.v
    allowed = CTX["sel_calls"]
    st = lambda t: (t.untyped_storage().data_ptr(), t.untyped_storage().nbytes())
    rec = dict(
        owner=sc.label,
        owner_rows=sc.max_m,
        cls=type(a).__name__,
        y=[list(b.y.shape), list(b.y.stride())],
        row=[list(b.row.shape), list(b.row.stride())],
        sc=[list(ca.sc.shape), list(ca.sc.stride())],
        scores=None if b.scores is None else list(b.scores.shape),
        completion=obj.head.completion,
        ptr=dict(y=b.y.data_ptr(), row=b.row.data_ptr(), sc=ca.sc.data_ptr()),
    )
    ok = (
        type(a).__call__ in allowed
        and ca.b is b
        and b.selective_scratch is sc
        and b.scores is None
        and b.producer.out is b.y
        and not obj.head.completion
        and b.y.data_ptr() == sc.y_buf.data_ptr()
        and tuple(b.y.shape) == (m, v)
        and b.y.stride() == (v, 1)
        and st(b.y) == st(sc.y_buf)
        and b.row.data_ptr() == sc.row_buf.data_ptr()
        and tuple(b.row.shape) == (v, m)
        and b.row.stride() == (m, 1)
        and st(b.row) == st(sc.row_buf)
        and ca.sc.data_ptr() == sc.sc_buf.data_ptr()
        and tuple(ca.sc.shape) == (m, v)
        and ca.sc.stride() == (v, 1)
        and st(ca.sc) == st(sc.sc_buf)
    )
    if not ok:
        raise RuntimeError(
            f"selscratch: M{m} selective pass does not hold the process scratch views {rec}"
        )
    return rec


def shared_z_check(obj, m):
    zo = CTX["z_owner"]
    route = "fallback" if hasattr(obj, "head") else "ordinary"
    fj = obj.head.fj if route == "fallback" else obj.fj
    z = fj.z
    rec = dict(
        owner=zo.label,
        owner_rows=zo.max_m,
        owner_ptr=zo.buf.data_ptr(),
        ptr=z.data_ptr(),
        shape=list(z.shape),
        stride=list(z.stride()),
        dtype=str(z.dtype),
        route=route,
        full_head=type(fj).__name__,
    )
    if (
        fj.z_owner is not zo
        or z.data_ptr() != zo.buf.data_ptr()
        or tuple(z.shape) != (m, zo.v)
        or z.stride() != (zo.v, 1)
        or m > zo.max_m
        or z.dtype != torch.float32
        or z.untyped_storage().data_ptr() != zo.buf.untyped_storage().data_ptr()
    ):
        raise RuntimeError(
            f"sharedz: M{m} full head does not hold the process score-owner view {rec}"
        )
    return rec


def kind_for(arm, m):
    """psr: P_fast at SUPPORT (48), F_joint elsewhere; fzc: F_joint everywhere."""
    if arm == "ext":
        return "E_l"
    if arm == "libc":
        return "L_c"
    if arm == "gfz":
        return "G_k"
    return "P_k" if arm == "psr" and (m in LOWP5 if LOWP5 else m in SUPPORT) else "F_k"


def head_for(arm, w, m, h):
    key = (arm, m)
    if key in HEADS:
        return HEADS[key], None
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(f"unwarmed {arm} head for {m} rows under capture")
    if m not in SELECTED:
        raise RuntimeError(f"{m} rows is not a selected bucket {SELECTED}")
    if w is not CTX.get("w"):
        raise RuntimeError("head call on a weight other than the TP2 binding")
    torch.cuda.synchronize()
    t0 = time.time()
    f0 = torch.cuda.mem_get_info()[0]
    kind = kind_for(arm, m)
    cls_ = {
        "P_k": PkServe,
        "F_k": FkServe,
        "E_l": ExtServe,
        "L_c": LibcServe,
        "G_k": GfServe,
    }[kind]
    if arm == "psr" and m in CQ_ROUTE:
        if (kind == "P_k") != (CQ_HEAD == "gt"):
            raise RuntimeError(f"cnq: kind {kind} at M{m} disagrees with {PK_CONTRACT}")
        cls_ = CqServe if kind == "P_k" else FcqServe
    obj = cls_(w, m)
    zrec = shared_z_check(obj, m) if SHARED_Z and kind != "E_l" else None
    srec = (
        selective_scratch_check(obj, m) if SELECTIVE_SCRATCH and kind == "P_k" else None
    )
    obj.real.fill_(m)  # eager warm-up state: every physical row real
    if getattr(obj, "external", None) is not None:
        import deep_gemm as DG
        from cn24_deepselect import FULL40, natural_inputs, qualify_projection

        natural, count, _ = natural_inputs(m, CTX["rank"], w.device)
        obj.native_dg = dict(
            obj.native_dg,
            external_projection=qualify_projection(
                obj, natural, count, CQ["w"], DG, SW.mm_canonical
            ),
        )
        if m == 40:
            full_hidden, full_count, _ = natural_inputs(
                m, CTX["rank"], w.device, FULL40
            )
            obj.native_dg["external_projection_full40"] = qualify_projection(
                obj, full_hidden, full_count, CQ["w"], DG, SW.mm_canonical, FULL40
            )
    tok = obj(h)
    obj.warm(h)
    torch.cuda.synchronize()
    live_rec = BLIVE.runtime(obj.head.a1p) if getattr(obj, "bound_live", None) else None
    RECORDS["heads"].append(
        dict(
            arm=arm,
            rows=m,
            kind=kind,
            config=obj.config,
            bound_live=live_rec,
            native_dg=getattr(obj, "native_dg", None),
            build_s=time.time() - t0,
            free_bytes_drop=f0 - torch.cuda.mem_get_info()[0],
            **({"z": zrec} if SHARED_Z else {}),
            **({"sel": srec} if srec else {}),
        )
    )
    HEADS[key] = obj
    return obj, tok


def reset_counters():
    """Zero every head's device counters at the plugin's first idle pass (error flags are never reset)."""
    for obj in HEADS.values():
        for k, t in obj.counters().items():
            if k in ("err", "body_err"):  # xch-live: sticky flags are never reset
                continue
            t.zero_()
    torch.cuda.synchronize()


def read_counters():
    """Host read of every head's device counters (idle path only)."""
    out = {}
    for (arm, m), obj in HEADS.items():
        out[f"{arm}:{m}"] = dict(
            kind=obj.kind, **{k: int(v.sum()) for k, v in obj.counters().items()}
        )
    return out
